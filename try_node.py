"""'MAGI-2 Home Try Values': one setting with several values in one Run. engine/try_values.py copies the part behind it before ComfyUI checks the workflow."""
import logging
import os
import re
import uuid

from .engine import try_values as T

log = logging.getLogger("MAGI-2 Home")
_wrong = {}                                                          # text of a node -> what is wrong with it, from the last Run
_written, _again = {}, {}                                            # id of a 'one clip' node -> its files, and how often one of them was gone


class Any(str):
    """A type that fits every input, also in a ComfyUI that compares types letter by letter."""
    __hash__ = str.__hash__

    def __ne__(self, other):
        return False


def describe(kind, name=None):
    """What an input of this node takes. Without a name: whether the node shows or saves something."""
    import nodes
    node = nodes.NODE_CLASS_MAPPINGS.get(kind)
    if name is None:
        return bool(getattr(node, "OUTPUT_NODE", False))
    try:
        given = node.INPUT_TYPES()
        found = next(part[name] for part in (given.get("required") or {}, given.get("optional") or {}) if name in part)
        type_, more = found[0], found[1] if len(found) > 1 and isinstance(found[1], dict) else {}
    except Exception:                                                # an input that grows, or a node that isn't installed
        return T.Setting("STRING" if re.search(r"prompt|text", name) else None)
    if isinstance(type_, (list, tuple)):
        return T.Setting("COMBO", list(type_))
    if type_ == "COMBO":
        return T.Setting("COMBO", list(more.get("options") or []))
    return T.Setting(type_ if type_ in ("INT", "FLOAT", "STRING", "BOOLEAN") else None)


def on_prompt(data):
    """ComfyUI calls this with every workflow that is started, before it looks for mistakes."""
    graph = data.get("prompt")
    if not isinstance(graph, dict) or not any(isinstance(n, dict) and n.get("class_type") == T.KIND for n in graph.values()):
        return data
    texts = [str((n.get("inputs") or {}).get("values")) for n in graph.values() if n.get("class_type") == T.KIND]
    for text in texts:
        _wrong.pop(text, None)
    try:
        new, found = T.expand(graph, describe)
    except T.Wrong as e:                                             # VALIDATE_INPUTS shows it at the node
        _wrong.update({text: str(e) for text in (texts if e.at is None else [str(graph[e.at]["inputs"].get("values", ""))])})
        return data
    if not found:
        return data
    log.info("Try Values: %s", ", ".join(f"{t.name} with {len(t.shown)} values" for t in found))
    out = {**data, "prompt": new}
    if data.get("partial_execution_targets"):
        out["partial_execution_targets"] = T.targets(data["partial_execution_targets"], new)
    return out


class MAGI2HomeTryValues:
    CATEGORY = "MAGI-2 Home/Tools"
    RETURN_TYPES, RETURN_NAMES = (Any("*"),), ("value",)
    OUTPUT_TOOLTIPS = ("For any setting of any node.",)
    FUNCTION = "first"
    DESCRIPTION = "What does this setting do? Connect the output to any setting. One Run makes everything behind it once for every value, and 'MAGI-2 Home Compare Clips' shows the results with their names. Two of these nodes make a grid."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "values": ("STRING", {"default": "", "multiline": True, "placeholder": "0.4, 0.6, 0.8", "tooltip": "With commas: 0.4, 0.6, 0.8 or euler, lcm. 1-4: whole numbers from 1 to 4. 0.2-0.8:0.2: in steps of 0.2. on, off for a switch. all: every choice of a menu. If a value holds commas, such as a prompt: one value per line."}),
        }, "optional": {
            "place": (list(T.PLACES), {"default": T.AUTO, "advanced": True, "tooltip": "With two of these nodes: whether these values become columns or rows. auto: the first node's become columns."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, values):
        return _wrong.get(str(values), True)

    def first(self, values, place=T.AUTO):                           # only if nothing is connected
        return (values,)


class MAGI2HomeTryKeep:
    """Writes the clip of one value to the disk and gives it on from there."""
    DEV_ONLY = True
    CATEGORY = "MAGI-2 Home/Tools"
    RETURN_TYPES, RETURN_NAMES = (Any("*"),), ("clip",)
    FUNCTION, OUTPUT_NODE = "keep", True
    DESCRIPTION = "Part of 'MAGI-2 Home Try Values', which adds it by itself."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip": ("VIDEO,IMAGE",), "name": ("STRING", {"default": ""}), "temporary": ("BOOLEAN", {"default": False})},
                "optional": {"fps": ("FLOAT", {"default": 12.5, "min": .01, "max": 1000.}), "audio": ("AUDIO",)}, "hidden": {"me": "UNIQUE_ID"}}

    @classmethod
    def IS_CHANGED(cls, me=None, **_):
        """Another value if a file was deleted: then it is written again."""
        if any(not os.path.exists(path) for path in _written.get(me, ())):
            _written.pop(me)
            _again[me] = _again.get(me, 0) + 1
        return _again.get(me, 0)

    def keep(self, clip, name="", temporary=False, fps=12.5, audio=None, me=None):
        import folder_paths
        import torch
        from comfy import model_management as mm
        from comfy_api.latest import InputImpl
        from .compare_node import Clip, whole, write
        folder = folder_paths.get_temp_directory() if temporary else folder_paths.get_output_directory()
        inside = "magi2_try" if temporary else "video/Try Values"
        os.makedirs(os.path.join(folder, inside), exist_ok=True)
        file = f"{T.file_name(name) or 'clip'} {uuid.uuid4().hex[:6]}"
        show = lambda ending: {"filename": file + ending, "subfolder": inside, "type": "temp" if temporary else "output"}
        if isinstance(clip, torch.Tensor) and len(clip) == 1:        # a picture
            from PIL import Image
            Image.fromarray(clip[0, ..., :3].clamp(0, 1).mul(255).round().byte().cpu().numpy()).save(os.path.join(folder, inside, file + ".png"))
            _written.setdefault(me, set()).add(os.path.join(folder, inside, file + ".png"))
            return {"ui": {"images": [show(".png")]}, "result": (clip,)}
        film = Clip(clip, fps, audio)
        w, h = (x // 2 * 2 for x in film.size)                       # H.264 takes even sizes

        def frames():
            i = 0
            while True:
                mm.throw_exception_if_processing_interrupted()
                one = film.frame(i, film.fps)
                if i and film.ended:
                    return
                yield one[:h, :w]
                i += 1

        def sound():
            s = film.sound()
            return (whole(s, film.count / film.fps)[:2].expand(2, -1).clone(), s.sample_rate) if s else (torch.zeros(2, round(film.count / film.fps * 48000)), 48000)
        path = os.path.join(folder, inside, file + ".mp4")
        try:
            write(path, frames(), (w, h), film.fps, sound)
        except BaseException:
            if os.path.exists(path):
                os.remove(path)
            raise
        _written.setdefault(me, set()).add(path)
        return {"ui": {"images": [show(".mp4")], "animated": (True,)}, "result": (InputImpl.VideoFromFile(path),)}


class MAGI2HomeTryGather:
    """Many clips on one wire, and as many names. A wire that brings several clips numbers them."""
    DEV_ONLY = True
    CATEGORY = "MAGI-2 Home/Tools"
    RETURN_TYPES, RETURN_NAMES = (Any("*"), "STRING", "INT"), ("clips", "names", "columns")
    INPUT_IS_LIST, OUTPUT_IS_LIST = True, (True, True, False)
    FUNCTION = "gather"
    DESCRIPTION = "Part of 'MAGI-2 Home Try Values', which adds it by itself."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"across": ("INT", {"default": 0, "min": 0, "max": 10 ** 9}), "wires": ("INT", {"default": 1, "min": 1, "max": 10 ** 9})},
                "optional": {k: v for i in range(1, T.AT_ONCE + 1) for k, v in ((f"clip_{i}", ("VIDEO,IMAGE",)), (f"name_{i}", ("STRING", {"default": ""})))}}

    def gather(self, across, wires, **given):
        clips, names = [], []
        for i in range(1, T.AT_ONCE + 1):
            some, called = given.get(f"clip_{i}", []), given.get(f"name_{i}", [""])
            clips += some
            names += called if len(called) == len(some) else [f"{called[0]} ({j + 1})" for j in range(len(some))]
        each, rest = divmod(len(clips), wires[0])                    # clips of one combination, all in the same row
        return clips, names, 0 if rest else across[0] * each


NODE_CLASS_MAPPINGS = {"MAGI2HomeTryValues": MAGI2HomeTryValues, "MAGI2HomeTryKeep": MAGI2HomeTryKeep, "MAGI2HomeTryGather": MAGI2HomeTryGather}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeTryValues": "MAGI-2 Home Try Values", "MAGI2HomeTryKeep": "MAGI-2 Home Try Values, one clip", "MAGI2HomeTryGather": "MAGI-2 Home Try Values, all clips"}


# ---- the page asks here

COUNTED = 2000                                                       # clips. The page asks while somebody types: with more it shows only their number


def look(body):
    """{"tries": [{"name", "shown", "mine"}], "clips", "seconds" or None, "partly", "why"} or {"error"}. body: {"graph", "me"}. All 'Try Values' of the workflow count: one Run makes them all."""
    from . import nodes_estimate as N
    graph = {str(k): {"class_type": str(n.get("class_type")), "inputs": n.get("inputs") or {}, **({"title": n["title"]} if n.get("title") else {})} for k, n in (body.get("graph") or {}).items() if isinstance(n, dict)}
    try:
        first, found, on = T.spread(graph, describe)
        listed = {"tries": [{"name": t.name, "shown": t.shown[:7] + ["…", t.shown[-1]] if len(t.shown) > 8 else t.shown, "count": len(t.shown), "mine": t.at == str(body.get("me"))} for t in found]}
        if not any(t["mine"] for t in listed["tries"]):
            return {"tries": []}
        many = sum(T.copies(found, on[k]) for k in first if N._runs(first, k))
        if max([many, *(T.copies(found, some) for some in on.values())]) > COUNTED:
            return {**listed, "clips": many, "seconds": None, "partly": True, "why": None}
        new, _ = T.expand(graph, describe)
    except T.Wrong as e:
        return {"error": str(e) if e.at in (None, str(body.get("me"))) else f"The other 'Try Values': {e}"}
    nodes_ = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in new.items()}
    known, clips, seconds, partly, why = {}, 0, 0., False, None
    for at in [k for k in nodes_ if N._runs(nodes_, k)]:
        alike = T.alike(nodes_, N._above(nodes_, at))
        if alike not in known:                                       # another seed or prompt takes as long
            with N._lock:
                known[alike] = N.answer(nodes_, sampler=at)["now"]
        a = known[alike]
        clips += max(1, round(a["total_s"] / a["per_clip_s"])) if a.get("total_s") and a.get("per_clip_s") else 1
        if a.get("fits") and a.get("total_s"):
            seconds += a["total_s"]
        else:
            partly, why = True, why or a.get("why")
    return {**listed, "clips": clips, "seconds": seconds or None, "partly": partly, "why": why}


def routes(server):
    import asyncio
    from aiohttp import web

    @server.routes.post("/magi2_home/try_values")
    async def try_values(request):
        try:
            body = await request.json()
            return web.json_response(await asyncio.get_running_loop().run_in_executor(None, look, body))
        except Exception as e:                                       # the node works without the time
            log.warning("The time for Try Values failed (%s)", type(e).__name__)
            return web.json_response({"error": "The time could not be calculated."}, status=500)


try:
    from server import PromptServer
    if getattr(PromptServer, "instance", None):
        PromptServer.instance.add_on_prompt_handler(on_prompt)
        routes(PromptServer.instance)
except ImportError:                                                  # outside ComfyUI
    pass

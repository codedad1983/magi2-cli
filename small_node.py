"""The optional node between 'MAGI-2 Home Load Model' and a sampler that makes the first steps at a smaller size."""
import os

from .engine import download

OWN, PIXELS, FOLDER, KNOWN = "picture upscaler (mamad8)", "pixels", "latent_upscale_models", {f.name: (key, f) for key, f in download.UPSCALER.items()}


INSIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine", "wan2.2_picture_upscaler_v2_mamad8.safetensors")          # comes with these nodes
SHA = "75b44423252b15613df4d42e3a915fff48577acfb8fd7d8399d8211679342e66"


def _inside():
    """The network for pictures that comes with these nodes, or None with a note if its file is damaged or gone."""
    import hashlib
    try:
        with open(INSIDE, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() == SHA:
                return INSIDE
        what = "damaged"
    except OSError:
        what = "missing"
    from .engine.settings import changed
    changed(f"Small steps: pixels instead of the {OWN}, because its file in these nodes is {what}. Install the nodes again.")
    return None


def _leaf(name):
    return name.replace("\\", "/").split("/")[-1]


def _found():
    import folder_paths
    try:
        return folder_paths.get_filename_list(FOLDER)
    except KeyError:                                                 # an older ComfyUI without this folder
        return []


def _upscalers():
    """The first one is the default: the first network of engine/download.py."""
    found = _found()
    there = {_leaf(name): name for name in found}
    ours = [there.get(name, name) for name in KNOWN]                 # also those that are not there yet: choose, press Download, go on
    return [*ours, OWN, PIXELS, *(name for name in found if name not in ours)]


def _path(name):
    """Also if the file lies in another folder than when the workflow was saved. None: not there, or cut off."""
    import folder_paths
    for n in sorted((n for n in _found() if _leaf(n) == _leaf(name)), key=lambda n: n != name):
        path = folder_paths.get_full_path(FOLDER, n)
        if path and (_leaf(n) not in KNOWN or download.whole(path, KNOWN[_leaf(n)][1].size)):
            return path
    return None


def first(name, node="MAGI-2 Home Choose Quality"):
    """name, for nodes that have no list of their own. While its file is missing: another network of ours for latents, or the one that comes with these nodes, with a note."""
    if _path(name):
        return name
    from .engine.settings import changed
    other = next((_leaf(path) for path in _spares(name)), OWN)
    why = f"missing. Press Download in '{node}'." if _leaf(name) in KNOWN else "not installed."
    changed(f"Small steps: {other}, because {_leaf(name)} is {why}")
    return other


def crisp(name, share):
    """share, for nodes that have no `detail` of their own. 0 with a network that it doesn't work with, and with a note while the file of v1 is missing."""
    if not share or not _takes_detail(name) or _path(download.CRISP):
        return share if share and _takes_detail(name) else 0.
    from .engine.settings import changed
    changed(f"Small steps: detail 0 instead of {share:g}, because {download.CRISP} is missing. Press Download in 'MAGI-2 Home Choose Quality'.")
    return 0.


def _takes_detail(name):
    """Whether `detail` works with this upscaler: a network between layers of the VAE, whatever its file is called. One of ours that is not there yet: all but the crisp one."""
    path = None if name in ("", PIXELS, OWN) else _path(name)
    if path is None:
        return "mamad8" in _leaf(name) and _leaf(name) in KNOWN and _leaf(name) != download.CRISP
    from .engine.upscale import look
    try:
        return look(path)[0] == "between"
    except Exception:                                                # not a network that we know: the Run says so
        return False


def missing(values):
    """For engine/download.py: which of the chosen networks have to come."""
    import folder_paths
    from .nodes import _places
    names = {_leaf(v) for v in values} | {download.CRISP for v in values if v.startswith("detail:") and _takes_detail(v.removeprefix("detail:"))}
    lost, cut = [name for name in KNOWN if name in names and _path(name) is None], {}
    try:
        folders = _places(FOLDER)
        cut = {KNOWN[_leaf(n)][0]: os.path.dirname(folder_paths.get_full_path(FOLDER, n)) for n in _found() if _leaf(n) in lost}
    except KeyError:
        folders = [os.path.join(folder_paths.models_dir, FOLDER)]
    return dict(one=[], others=[KNOWN[name][0] for name in lost], folders={FOLDER: folders}, cut=cut)


download.finders["upscaler"] = missing


def _file(name):
    if name in (None, PIXELS):
        return None
    if name == OWN or _leaf(name) == os.path.basename(INSIDE) and _path(name) is None:
        return _inside()
    path = _path(name)
    if path is None:
        known = KNOWN.get(_leaf(name))
        raise FileNotFoundError(f"{_leaf(name)} is missing. Press Download in 'MAGI-2 Home Small Steps', or put it in models/{FOLDER} yourself: {download.link(known[1])}" if known else f"{name} was not found. Choose another upscaler in 'MAGI-2 Home Small Steps'.")
    return path


def _spares(name):
    """Our own networks for latents on this PC, the newest first: one of them takes the place of a chosen file that doesn't fit. engine/small.py looks into them."""
    if name in (None, PIXELS, OWN):
        return ()
    found = sorted({_leaf(n) for n in _found() if "mamad8" in _leaf(n) and _leaf(n).startswith("wan2.2_latent")}, reverse=True)
    return tuple(path for path in map(_path, found) if path and _leaf(path) != _leaf(name))


class MAGI2HomeSmallSteps:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "set"
    DESCRIPTION = "Experimental. Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Connect a second one for another size in between."

    @classmethod
    def INPUT_TYPES(cls):
        names = _upscalers()
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE. It enlarges the clip between the small and the large steps."}),
            "small_steps": ("INT", {"default": 4, "min": 0, "max": 10000, "tooltip": "How many steps, from the first on, are small. More is faster and a little softer. 0: none."}),
            "scale": ("FLOAT", {"default": 0.75, "min": 0.01, "max": 1.0, "step": 0.05, "round": 0.001, "tooltip": "Size of the small steps: 0.75 is three quarters of the width and height. Smaller is faster, but below 0.75 fine details suffer."}),
        }, "optional": {
            "upscaler": (names, {"default": names[0], "tooltip": "What enlarges the clip after the small steps. v1: after the first step. v3: after most of them. Choose one, then press Download. pixels and picture upscaler (mamad8) need no download, but take longer."}),
            "detail": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "round": 0.001, "tooltip": "How crisp the enlarged clip is, with v2 and v3. 0: as they make it. 1: as crisp as v1. 0.3 looks closest to a clip made at full size. Needs the file of v1 too."}),
            "light": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.1, "round": 0.001, "advanced": True, "tooltip": "How far light and colour go to what MAGI-2 has at this size. 0: as the upscaler makes them. 1: all the way. Higher: further. Best: 1 after the first step, 0.3 later with v2 or v3. With a first or last picture, a clip before or a kept area it does nothing."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, upscaler=None):                         # a file that is missing is told when the node runs, and only if it is needed
        return True

    @classmethod
    def IS_CHANGED(cls, detail=0., upscaler=None, **others):
        """ComfyUI keeps what set() gave. When the upscaler was missing, or v1 for `detail`, and is there now, the next Run takes it."""
        there = bool(detail != 0 and _path(download.CRISP))          # None: a wire, whose value is not known here
        return there if upscaler in (None, OWN, PIXELS) or _path(upscaler) else f"{there}, without the upscaler"

    def set(self, model, vae, small_steps, scale, upscaler=None, detail=0.0, light=0.0):                        # light: 0 in a workflow from before 2.9.0, so that its seed gives the same clip
        from .engine.small import Choice
        from .nodes import WRONG_VAE
        if small_steps and getattr(vae, "latent_channels", 48) != 48:
            raise ValueError(WRONG_VAE)
        if small_steps and scale < 1 and upscaler not in (None, OWN, PIXELS) and _leaf(upscaler) != os.path.basename(INSIDE):
            upscaler = first(upscaler, "MAGI-2 Home Small Steps")
        return ({**model, "small": sorted([*(model.get("small") or ()), Choice(small_steps, scale, vae, network=_file(upscaler), spare=_spares(upscaler), detail=detail, crisp=_path(download.CRISP) if detail else None, light=light)], key=lambda one: one.steps)} if small_steps and scale < 1 else model,)


NODE_CLASS_MAPPINGS = {"MAGI2HomeSmallSteps": MAGI2HomeSmallSteps}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeSmallSteps": "MAGI-2 Home Small Steps"}

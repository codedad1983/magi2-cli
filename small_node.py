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
    found = _found()
    there = {_leaf(name): name for name in found}
    ours = [there.get(name, name) for name in KNOWN]                 # also those that are not there yet: choose, press Download, go on
    return [OWN, PIXELS, *ours, *(name for name in found if name not in ours)]


def _path(name):
    """Also if the file lies in another folder than when the workflow was saved. None: not there, or cut off."""
    import folder_paths
    for n in sorted((n for n in _found() if _leaf(n) == _leaf(name)), key=lambda n: n != name):
        path = folder_paths.get_full_path(FOLDER, n)
        if path and (_leaf(n) not in KNOWN or download.whole(path, KNOWN[_leaf(n)][1].size)):
            return path
    return None


def missing(values):
    """For engine/download.py: which of the chosen networks have to come."""
    import folder_paths
    from .nodes import _places
    lost, cut = [name for name in KNOWN if name in map(_leaf, values) and _path(name) is None], {}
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


class MAGI2HomeSmallSteps:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "set"
    DESCRIPTION = "Experimental. Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Connect a second one for another size in between."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE. It enlarges the clip between the small and the large steps."}),
            "small_steps": ("INT", {"default": 4, "min": 0, "max": 10000, "tooltip": "How many steps, from the first on, are small. More is faster and a little softer. 0: none."}),
            "scale": ("FLOAT", {"default": 0.75, "min": 0.01, "max": 1.0, "step": 0.05, "round": 0.001, "tooltip": "Size of the small steps: 0.75 is three quarters of the width and height. Smaller is faster, but below 0.75 fine details suffer."}),
        }, "optional": {
            "upscaler": (_upscalers(), {"default": OWN, "tooltip": f"How the clip grows. {OWN}: the sharpest, about 7 s for 5 s of video at 1280 x 720. pixels: the same way with a plain filter. The two files take 0.1 s, "
                                                                   "but people who move get less clean edges: choose one, then press Download. wan2.2_latent_upscaler_v1_mamad8 is LBH's network trained further, with cleaner edges, and runs only in our nodes. "
                                                                   "wan2.2_latent_resizer_fp16 is LBH's own."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, upscaler=None):                         # a file that is missing is told when the node runs, and only if it is needed
        return True

    def set(self, model, vae, small_steps, scale, upscaler=None):
        from .engine.small import Choice
        from .nodes import WRONG_VAE
        if small_steps and getattr(vae, "latent_channels", 48) != 48:
            raise ValueError(WRONG_VAE)
        return ({**model, "small": sorted([*(model.get("small") or ()), Choice(small_steps, scale, vae, network=_file(upscaler))], key=lambda one: one.steps)} if small_steps and scale < 1 else model,)


NODE_CLASS_MAPPINGS = {"MAGI2HomeSmallSteps": MAGI2HomeSmallSteps}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeSmallSteps": "MAGI-2 Home Small Steps"}

"""'MAGI-2 Home EntroPack Mix': weights of a size you choose, from the parts of Alissonerdx's EntroPack."""
import os

from .engine import download, entropack_mix as M

SPACE = "|"                                                          # between the values of one node, as web/download.js sends them


def _folder(mix):
    """Where this mix lies, or will: where it was begun, else the first folder with enough room."""
    from .nodes import _places
    some = [os.path.join(f, M.name(mix)) for f in download._reachable(_places("diffusion_models"))]
    return next((f for f in some if os.path.isdir(f)), None) or next((f for f in some if download._disk(f)[1] >= M.total(mix) + download.RESERVE), some[0])


def _others(mix):
    """The folders with parts of EntroPack that are here."""
    from .nodes import _found
    return [str(path) for name, path in _found("experts").items() if os.path.isdir(path) and os.path.basename(path) != M.name(mix)]


def _read(value):
    gb, way, layers = (value.split(SPACE, 2) + ["", ""])[:3]
    return M.make(float(gb), way, layers)


def missing(values):
    """For engine/download.py."""
    mixes, others, need = {}, [], {}
    for value in values:
        try:
            mixes.setdefault(M.name(mix := _read(value)), mix)
        except ValueError:                                           # not clear yet: the node says so when it runs
            pass
    folders = []
    for mix in list(mixes.values())[:1]:                             # one after the other: each is over 100 GB
        folder, shared = _folder(mix), _others(mix)
        lost = M.missing(mix, folder, shared)
        need, folders = lost, [os.path.dirname(folder)]
        others.append(f"EntroPack mix: {M.total(mix) / 1e9:.0f} GB, {M.bits(mix):.2f} bits")
    download.EXTRAS["entropack"][0].update(need)
    return dict(one=[], others=list(need), cut={}, folders={"diffusion_models": folders}, offer=others[0] if others else None)


def _share(values):
    for value in values[:1]:
        mix = _read(value)
        M.share(mix, _folder(mix), _others(mix))


download.EXTRAS["entropack"], download.finders["entropack"], download.before["entropack"] = ({}, {}), missing, _share


class MAGI2HomeEntroPackMix:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("plan",)
    OUTPUT_TOOLTIPS = ("The size of the mix, and how many bits each layer gets.",)
    FUNCTION = "show"
    OUTPUT_NODE = True
    DESCRIPTION = "Experimental. Weights in the size you want, from 114 to 213 GB: every layer comes from one of Alissonerdx's five EntroPack sizes. Press Download, then choose the mix in 'Load Model'. No other node needs this one."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "gb": ("FLOAT", {"default": 160.0, "min": 1.0, "max": 1000.0, "step": 1.0, "tooltip": "How large the weights may be, in GB. Every step reads all of them, from RAM or from the SSD. Smaller is faster, larger more precise. 114 is the least, 213 the most that exists."}),
            "more_bits_for": ([M.EDGES, M.EVEN], {"default": M.EDGES, "tooltip": f"{M.EDGES}: the largest size that fits, and what is left goes to the first and last layers. It is a rule of thumb. {M.EVEN}: one size for all layers."}),
        }, "optional": {
            "layers": ("STRING", {"default": "", "advanced": True, "tooltip": f"Your own choice: 2-6:3.4, 33-37:3.4 gives these layers 3.4 bits. The others get the largest size that still fits into gb. Layers: 2 to 37. Sizes: {', '.join(M.rates())}. Empty: as more_bits_for says."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, layers="", gb=None):
        try:
            M.make(gb or 160., M.EDGES, layers or "")
        except ValueError as e:
            return str(e)
        return True

    @classmethod
    def IS_CHANGED(cls, **values):                                   # the files can arrive between two runs
        return float("nan")

    def show(self, gb, more_bits_for=M.EDGES, layers=""):
        mix = M.make(gb, more_bits_for, layers)
        size, lost = M.total(mix) / 1e9, M.missing(mix, _folder(mix), [])
        text = f"{M.name(mix)}: {size:.1f} GB, {M.bits(mix):.2f} bits on average.\nBits by layer: {M.spans(mix)}.\n"
        text += f"{len(lost)} of 42 files are missing: press Download." if lost else "It is there. Choose it in 'Load Model'."
        if size > gb:
            text += f"\nThis is more than {gb:g} GB: " + ("your layers need it." if layers.strip() else "there is no smaller size.")
        return {"ui": {"text": [text]}, "result": (text,)}


NODE_CLASS_MAPPINGS = {"MAGI2HomeEntroPackMix": MAGI2HomeEntroPackMix}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeEntroPackMix": "MAGI-2 Home EntroPack Mix"}

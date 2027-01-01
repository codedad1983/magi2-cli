"""From Decode into the file without a stop: 'Save Clip' takes the pictures out of the decoder as they are finished, while FFmpeg writes those before them.
The wire between the two nodes stays an IMAGE. It holds a Later: a tensor whose pictures are decoded when somebody wants them. Save Clip asks for them in pieces, any other
node just uses the tensor, and then the whole clip is decoded as always."""
import logging

import numpy as np
import torch
from torch.utils._pytree import tree_map

log = logging.getLogger("MAGI-2 Home")
SAVE, SETTING = "MAGI2HomeSaveClip", "while_decoding"
KNOWN = {"shape", "ndim", "dtype", "device", "layout", "requires_grad", "is_cuda", "is_cpu", "is_mps", "is_meta", "is_sparse", "is_nested", "is_quantized", "nbytes", "itemsize",      # what is known
         "size", "dim", "numel", "nelement", "element_size", "is_floating_point", "is_complex", "is_inference", "__len__", "__hash__", "get_device"}                                     # without the pictures


class Again(RuntimeError):
    """The pictures did not come in pieces. The usual way, .whole(), can still work."""


class Later(torch.Tensor):
    """The frames of a clip, [frames, height, width, 3] from 0 to 1, that are not decoded yet. whole() -> all of them, as always. pieces(deep) -> a generator of them as numpy, with 8 or 16 bits per colour."""
    @staticmethod
    def __new__(cls, shape, whole, pieces):
        self = torch.Tensor._make_wrapper_subclass(cls, shape, dtype=torch.float32, device="cpu")
        self._whole, self._pieces, self._all = whole, pieces, None
        return self

    def whole(self):
        if self._all is None:
            self._all, self._whole, self._pieces = self._whole(), None, None
        return self._all

    def waits(self):
        return self._all is None

    def pieces(self, deep):
        return self._pieces(deep)

    def __repr__(self):
        return f"<{len(self)} frames, {'not decoded yet' if self.waits() else 'decoded'}>"

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", "")
        if name == "__get__":
            name = getattr(func.__self__, "__name__", "")
        if name in KNOWN:
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **(kwargs or {}))
        return cls._with_pictures(func, args, kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        return cls._with_pictures(func, args, kwargs)

    @staticmethod
    def _with_pictures(func, args, kwargs):
        args, kwargs = tree_map(lambda x: x.whole() if isinstance(x, Later) else x, (args, kwargs or {}))
        return func(*args, **kwargs)


class Kept:
    """The frames of a Later in RAM with 8 or 16 bits per colour, a quarter or half of the usual: for more than one pass over them."""
    ndim = 4

    def __init__(self, later, deep):
        self.shape, at = tuple(later.shape), 0
        self.frames = np.empty(self.shape, "<u2" if deep else "u1")
        for piece in later.pieces(deep):
            self.frames[at:at + len(piece)] = piece
            at += len(piece)

    def __len__(self):
        return len(self.frames)

    def __iter__(self):
        return iter(self.frames)


def waiting(images):
    return isinstance(images, Later) and images.waits()


def kept(images, deep):
    try:
        return Kept(images, deep)
    except (Again, MemoryError) as e:
        log.info("Save Clip: the clip is decoded as a whole: %s", e)
    return images.whole()


def numbers(frames, deep):
    """Frames from 0 to 1 -> whole numbers with 8 or 16 bits, on the processor. The same rounding on the card and here."""
    x = frames.float().clamp(0, 1).mul_(65535 if deep else 255).round_()
    return x.to(torch.int32).cpu().numpy().astype("<u2") if deep else x.to(torch.uint8).cpu().numpy()


def depth(kept, deep):
    """Kept frames with 16 or 8 bits per colour, as this file needs them: if a codec with 10 bits fails, one with 8 takes its place."""
    if (kept.dtype.itemsize > 1) == bool(deep):
        return kept
    return kept.astype("<u2") * 257 if deep else ((kept.astype(np.uint32) + 128) // 257).astype(np.uint8)


def straight(graph, node):
    """Whether the pictures of this Decode go into one 'Save Clip' and nowhere else, and it wants them as they come. graph: ComfyUI's hidden PROMPT."""
    goes = lambda v: isinstance(v, (list, tuple)) and len(v) == 2 and str(v[0]) == str(node) and v[1] == 0
    to = [it for it in (graph or {}).values() if any(goes(v) for v in it.get("inputs", {}).values())]
    return len(to) == 1 and to[0].get("class_type") == SAVE and to[0]["inputs"].get(SETTING) is True

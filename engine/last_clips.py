"""The clips of the last Runs stay here, so that nothing is computed again when only something behind the sampler changes.

ComfyUI keeps them too, but forgets everything when RAM gets short, and our weights take what is free. Only the latents stay: 30 s at 1280x720 are 65 MB."""
import dataclasses
import hashlib
import logging
import os
import sys
from collections import OrderedDict

import torch

from . import kept_inputs
from .resume import _feed, stamp

log = logging.getLogger("MAGI-2 Home")
CLIPS, MOST = 12, 4e8                                                # so many, and so many bytes
SAME = "This clip is from an earlier Run with the same settings, so nothing was computed. For another clip, change the seed."
_clips = OrderedDict()                                               # checksum -> (bytes, latent, samples, report)


def _parts(x, compare_only=False):
    if isinstance(x, dict):
        return x.values()
    if isinstance(x, (list, tuple, set, frozenset)):
        return x
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return [getattr(x, f.name) for f in dataclasses.fields(x) if not compare_only or f.compare]
    if hasattr(x, "__dict__") and not isinstance(x, torch.Tensor) and not callable(x):
        return vars(x).values()
    return ()


def _files(x, seen=None):
    """The files that x names. One that was replaced by another of the same name makes another clip."""
    if isinstance(x, (str, os.PathLike)):
        return [str(x)] if os.path.isabs(x) and os.path.exists(x) else []
    if seen is None:
        seen = set()
    if id(x) in seen:
        return []
    seen.add(id(x))
    return [file for part in _parts(x, compare_only=True) for file in _files(part, seen)]


def _bytes(x, seen=None):
    if seen is None:
        seen = set()
    if id(x) in seen:
        return 0
    seen.add(id(x))
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    return sum(_bytes(part, seen) for part in _parts(x))


def key(model, *settings):
    """The checksum of all that shapes a clip. None: not in ComfyUI, `keep` is off, or something has no checksum."""
    if getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None) is None or not kept_inputs.wanted():
        return None
    try:
        h = hashlib.sha256()
        _feed(h, [model, [stamp(file) for file in _files(model)], [type(x).__name__ for x in settings], settings])
        return h.hexdigest()
    except Exception as e:
        log.debug("This clip has no checksum: %r", e)
        return None


def get(known):
    """What the sampler gave for these settings, or None."""
    if known not in _clips:
        return None
    _clips.move_to_end(known)
    _, latent, samples, report = _clips[known]
    log.info(SAME)
    return dict(latent), list(samples), f"{SAME}\n\n{report}"


def put(known, latent, samples, report):
    if known is None:
        return
    seen = set()
    size = _bytes(latent, seen) + _bytes(samples, seen)
    _clips[known] = size, dict(latent), list(samples), report
    while len(_clips) > CLIPS or len(_clips) > 1 and sum(clip[0] for clip in _clips.values()) > MOST:
        _clips.popitem(last=False)


def clear():
    _clips.clear()

"""Runs the sampler with the hmai kernels and loader, and keeps the weights in RAM between clips."""
import logging
import sys
from threading import Lock

log = logging.getLogger(__name__)
_LOCK = Lock()
_KEPT = {"root": None, "session": None}  # one model at a time: the weights fill most of the RAM


def release():
    """Give back the RAM and VRAM held by the kept weights."""
    session, _KEPT["session"], _KEPT["root"] = _KEPT["session"], None, None
    if session is not None:
        session.release()


def _hook_free_button():
    """ComfyUI's "Unload Models" button and its out-of-memory cleanup also give back our RAM."""
    from comfy import model_management as mm

    old = mm.unload_all_models
    if getattr(old, "_hmai_magi2", False):
        return

    def unload_all_models(*args, **kwargs):
        if _LOCK.acquire(blocking=False):  # never while a clip is being sampled
            try:
                release()
            finally:
                _LOCK.release()
        return old(*args, **kwargs)

    unload_all_models._hmai_magi2 = True
    mm.unload_all_models = unload_all_models


def _load_hmai():
    if not sys.platform.startswith("linux"):
        log.warning("HmAI MAGI-2 was only tested on Linux.")
    try:
        import triton  # noqa: F401
    except ImportError as e:
        raise RuntimeError("HmAI MAGI-2 needs Triton. Run: python -m pip install triton (Linux only), "
                           "then restart ComfyUI.") from e
    from .hmai import attention, loader
    return attention, loader


def run(model, tokens, device, text, width, height, seconds, fps, steps, seed, **kw):
    import torch
    from comfy import model_management as mm
    from .backend.sampler import sample

    if device.type != "cuda":
        raise RuntimeError("HmAI MAGI-2 needs an NVIDIA GPU with CUDA.")
    attention, loader = _load_hmai()
    _hook_free_button()
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError("Another HmAI MAGI-2 sampler is already running.")
    try:
        # hmai picks SageAttention on first use and remembers it. A stored None selects the stock attention.
        if model["attention"] == "pytorch":
            attention._state["sage"] = None
        elif attention._state.get("sage") is None:
            attention._state.clear()
        if model["attention"] == "sageattention":
            try:
                import sageattention  # noqa: F401
            except ImportError as e:
                raise RuntimeError("SageAttention is not installed. See the README, or set attention to auto.") from e
        if _KEPT["root"] != model["root"]:
            release()
        if _KEPT["session"] is None:
            _KEPT.update(root=model["root"], session=loader.Session())
        session = _KEPT["session"]
        limits = {k: v for k, v in (("ram_gib", model["ram_gb"]), ("vram_gib", model["vram_gb"])) if v >= 0}
        swap = loader.plan(tokens, device, session, **limits)
        return sample(model["root"], swap, text, width, height, seconds, fps, steps, seed, device,
                      files=model["files"], session=session, **kw)
    except torch.cuda.OutOfMemoryError as e:
        release()
        raise RuntimeError("MAGI-2 ran out of VRAM. Use a smaller or shorter clip, or lower vram_gb in "
                           "HmAI MAGI-2 Load Model.") from e
    except MemoryError as e:
        release()
        raise RuntimeError("MAGI-2 ran out of RAM. Close other programs or lower ram_gb in "
                           "HmAI MAGI-2 Load Model.") from e
    finally:
        try:
            if not model["keep_in_ram"]:
                release()
            mm.soft_empty_cache()
        finally:
            _LOCK.release()

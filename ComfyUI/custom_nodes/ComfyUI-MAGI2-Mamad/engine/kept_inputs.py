"""Encoded pictures, videos and sounds, kept in ComfyUI's user folder beside the prompts (kept_texts.py): after a restart, or after a change of something else, they are there at once and no VAE is loaded.

One file per piece. Its name is a checksum of the pixels or samples as the encoder gets them, of the encoder's file and of everything else that shapes the result. No name of a file of the user is written anywhere.
Whatever is not certain, such as another VAE, a changed one or one that ran out of memory and worked in tiles, is encoded every time."""
import contextlib
import functools
import hashlib
import logging
import os
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import ear_vae, kept_texts
from .resume import _feed, _raw, _remove, stamp

log = logging.getLogger("MAGI-2 Home")
MOST = 1e9                                                           # bytes of all files. A picture of 1 megapixel takes 0.8 MB, 30 s of a reference video 32 MB
DAYS = 7                                                             # a picture can be made again from its file, so one that nobody uses doesn't stay
START, END = "input_", kept_texts.END
THREADS = min(8, os.cpu_count() or 1)
_seen = weakref.WeakKeyDictionary()                                  # the file of a loaded VAE as it was when it was used for the first time


def folder():
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), "magi2_home", "inputs")


def wanted():
    """Not with `keep` off in 'Text Encode', the switch for all that is kept, and not with MAGI2_KEEP=0 in the environment."""
    if os.environ.get("MAGI2_KEEP") == "0":
        return False
    server = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
    if server is None:
        return True
    for item in list(server.prompt_queue.currently_running.values()):
        graph = item[2]
        for node in graph.values():
            if node.get("class_type") == "MAGI2HomeTextEncode":
                keep = node["inputs"].get("keep", True)
                if isinstance(keep, (list, tuple)):                  # a wire: from a node with one value
                    keep = next(iter(graph.get(str(keep[0]), {}).get("inputs", {}).values()), True)
                if keep is False:
                    return False
    return True


def checksum(x):
    """Of a tensor, piece by piece on several threads: 4 GB of pictures take a second or two instead of many."""
    x = x.detach()
    pieces = x.split(max(1, 2 ** 24 // max(1, x[:1].numel() * x.element_size())))
    with ThreadPoolExecutor(THREADS) as pool:
        sums = list(pool.map(lambda piece: hashlib.sha256(_raw(piece)).digest(), pieces))
    return hashlib.sha256(f"{x.dtype} {tuple(x.shape)}".encode() + b"".join(sums)).hexdigest()


@functools.lru_cache(maxsize=8)
def _maker(device, kind):
    """What makes the numbers: our code, ComfyUI's, PyTorch and the card."""
    here, h = Path(__file__).parent, hashlib.sha256()
    if kind == "sound":
        files = [here / "ear_vae.py"]
    else:
        import comfy.latent_formats
        import comfy.ldm.wan.vae
        import comfy.ldm.wan.vae2_2
        import comfy.ops
        import comfy.sd
        files = [here / "frames.py", here / "fast_vae.py", *(m.__file__ for m in (comfy.latent_formats, comfy.ldm.wan.vae, comfy.ldm.wan.vae2_2, comfy.ops, comfy.sd))]
    for file in files:
        h.update(Path(file).read_bytes())
    return h.hexdigest(), torch.__version__, torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else str(device)


def _vae(vae):
    """What tells this VAE from others, or None if that isn't certain."""
    import comfy.sd
    from comfy.ldm.wan.vae2_2 import WanVAE
    from . import fast_vae
    model, patcher = getattr(vae, "first_stage_model", None), getattr(vae, "patcher", None)
    if type(vae) is not comfy.sd.VAE or type(model) is not WanVAE or "encode" in vars(vae) or "encode" in vars(model) or any(getattr(vae, "seamless_tiling", ())):
        return None
    if getattr(patcher, "patches", None) or getattr(patcher, "object_patches", None) or getattr(patcher, "weight_wrapper_patches", None):
        return None
    init = getattr(patcher, "cached_patcher_init", None)             # (function, (path, ...)), from ComfyUI's own loaders
    path = init[1][0] if init and init[1] and isinstance(init[1][0], (str, os.PathLike)) else None
    if path is not None:
        now = stamp(path)
        if _seen.setdefault(model, now) != now:                      # the file was replaced, but ComfyUI still works with the old one
            return None
        what = now
    else:                                                            # an older ComfyUI or another loader: the weights themselves, 0.3 GB
        what = _seen.get(model) or _seen.setdefault(model, [(name, checksum(x)) for name, x in sorted(model.state_dict().items()) if name.startswith(("encoder.", "conv1."))])
    attention = getattr(getattr(model.encoder.middle[1], "optimized_attention", None), "__name__", "")
    return [what, str(vae.vae_dtype), str(vae.vae_output_dtype()), attention, bool(fast_vae.of(vae)), *_maker(str(vae.device), "picture")]


def read(path, good):
    from safetensors.torch import load
    try:
        x = load(Path(path).read_bytes())["latent"]
        if not good(x) or not x.isfinite().all():
            raise ValueError("not an encoded piece")
        os.utime(path)                                               # the ones used last stay the longest
        return x
    except FileNotFoundError:
        return None
    except Exception as e:                                           # broken: it is made again
        log.info("A kept picture, video or sound could not be read (%s: %s). It is encoded again.", type(e).__name__, e)
        _remove(path)
        return None


def write(path, x):
    x = x.detach().cpu()
    if x.numel() * x.element_size() < MOST / 2:
        kept_texts.write(path, x.contiguous().clone(), "latent")
        clean(os.path.dirname(path))


def clean(where):
    kept_texts.clean(where, MOST, START, DAYS)


def _kept(what, name, make, good, where):
    """what(): everything that shapes the result, or None. make(whole) -> the latent; it appends to `whole` if the result may be kept."""
    path = None
    with contextlib.suppress(OSError):                               # also with `keep` off: what is there from before goes in time
        clean(where or folder())
    try:
        if wanted():
            parts = what()
            if parts is not None:
                h = hashlib.sha256()
                _feed(h, parts)
                path = os.path.join(where or folder(), START + h.hexdigest()[:40] + END)
                old = read(path, good)
                if old is not None:
                    log.info("%s: kept from an earlier run", name)
                    return old
    except Exception as e:
        path = None
        log.info("%s: not kept this time (%s: %s).", name, type(e).__name__, e)
    whole = []
    new = make(whole)
    if path and whole and good(new):
        try:
            write(path, new)
        except Exception as e:                                       # a full disk
            log.info("%s: could not be kept (%s: %s).", name, type(e).__name__, e)
    return new


def pictures(vae, frames, make, where=None):
    """frames [T, H, W, 3] from 0 to 1 -> [48, t, h, w], normalised, from the disk or from make(whole)."""
    def what():
        known = _vae(vae)
        return known and [known, checksum(frames)]
    return _kept(what, "Pictures" if len(frames) > 1 else "Picture", make, lambda x: x.ndim == 4 and x.shape[0] == 48 and x.dtype == torch.float32 and x.numel(), where)


def sound(file, stats, wave, ready=None, where=None):
    """A wave [2, samples] at 44.1 kHz -> normalised latents [n, 64], from the disk or from the encoder. ready: empties the card before it and gives ComfyUI's memory manager back."""
    from comfy import model_management as mm

    def make(whole):
        if ready is None:
            from ..nodes import _empty_card
            _empty_card()
        else:
            ready()
        try:
            with torch.inference_mode():
                out = ear_vae.encode(file, stats, wave, mm.get_torch_device(), interrupt=mm.throw_exception_if_processing_interrupted)
        finally:
            mm.soft_empty_cache()
        whole.append(1)
        return out
    return _kept(lambda: [stamp(file), Path(stats).read_bytes().hex(), checksum(wave.T), *_maker(str(mm.get_torch_device()), "sound")] if file else None,
                 "Sound", make, lambda x: x.ndim == 2 and x.shape[1] == 64 and x.dtype == torch.float32 and len(x), where)

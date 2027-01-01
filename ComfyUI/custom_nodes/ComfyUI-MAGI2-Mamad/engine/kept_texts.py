"""Encoded prompts, kept in ComfyUI's user folder: after a restart the same prompt is there at once, and the text encoder's file is not read.

One file per prompt. Its name is a checksum of the prompt, its references, the encoder's file and everything else that shapes the result, so another of these is another file. The prompt itself is written nowhere."""
import functools
import hashlib
import logging
import os
import time
from pathlib import Path

import torch

from . import system
from .resume import _feed, _remove, stamp

log = logging.getLogger("MAGI-2 Home")
MOST = 300e6                                                         # bytes of all files. A prompt of 200 tokens takes 2 MB
START, END = "text_", ".safetensors"


def folder():
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), "magi2_home", "texts")


@functools.lru_cache(maxsize=8)
def _maker(device):
    """What makes the numbers: our code, ComfyUI's, PyTorch and the card. After a change of one of them, the prompt is encoded again."""
    import comfy.ops
    import comfy.text_encoders.llama
    import comfy.text_encoders.qwen35 as qwen
    here, h = Path(__file__).parent, hashlib.sha256()
    for file in (here / "text.py", here / "references.py", *(m.__file__ for m in (comfy.ops, comfy.text_encoders.llama, qwen))):
        h.update(Path(file).read_bytes())
    card = torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else str(device)
    return h.hexdigest(), torch.__version__, card, getattr(qwen.optimized_attention_for_device(torch.device(device), mask=True, small_input=True), "__name__", "")


def _stamp(encoder):
    """The usual file as ever. For the others, all their parts and what unpacks them count too."""
    from . import text_formats
    if not text_formats.special(encoder):
        return stamp(encoder)
    eyes = text_formats.with_eyes(encoder)
    return [stamp(p) for p in text_formats.files_of(encoder)] + [stamp(getattr(eyes, "path", None)), hashlib.sha256(Path(text_formats.__file__).read_bytes()).hexdigest()]


def paths(encoder, prompts, groups, device, where=None):
    """One path per prompt. prompts: texts, or lists of tokens. groups: the references that the encoder sees."""
    where, seen = where or folder(), hashlib.sha256()
    raw = lambda x: None if x is None else torch.from_numpy(x)
    _feed(seen, [_stamp(encoder), _maker(str(device)), [(g.kind, raw(g.image), raw(g.video_frames), g.video_fps) for g in groups]])
    out = []
    for prompt in prompts:
        h = seen.copy()
        _feed(h, prompt)
        out.append(os.path.join(where, START + h.hexdigest()[:40] + END))
    return out


def read(path):
    """[tokens, width], or None."""
    from safetensors.torch import load
    try:
        text = load(Path(path).read_bytes())["text"]
        if text.ndim != 2 or not len(text) or text.dtype != torch.bfloat16 or not text.isfinite().all():
            raise ValueError("not an encoded prompt")
        os.utime(path)                                               # the ones used last stay the longest
        return text
    except FileNotFoundError:
        return None
    except Exception as e:                                           # broken: it is made again
        log.info("A kept prompt could not be read (%s: %s). It is encoded again.", type(e).__name__, e)
        _remove(path)
        return None


def write(path, text, name="text"):
    from safetensors.torch import save
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = f"{path}.{os.getpid()}.part"
    try:
        Path(part).write_bytes(save({name: text.contiguous()}))
        system.replace(part, path)
    finally:
        _remove(part)


def clean(where, most=None, start=START, days=None):
    """Removes the files that were not used for the longest time, until the rest is small enough. days: also all that were not used for so long."""
    most = MOST if most is None else most
    files = [(e.stat().st_mtime, e.stat().st_size, e.path) for e in os.scandir(where) if e.name.startswith(start) and e.name.endswith((END, ".part")) and e.is_file(follow_symlinks=False)]
    left = sum(size for _, size, _ in files)
    for date, size, path in sorted(files):
        if left > most or path.endswith(".part") and date < time.time() - 3600 or days and date < time.time() - days * 86400:
            left -= size
            _remove(path)


def encode(make, encoder, prompts, groups, device, keep=True, where=None):
    """(what make(prompts) gives, how many of them were made). make is asked only for prompts that are not there yet. Whatever goes wrong with the files, the prompts are encoded."""
    if not keep or os.environ.get("MAGI2_KEEP") == "0":
        return make(prompts), len(prompts)
    try:
        files = paths(encoder, prompts, groups, device, where)
        texts = [read(path) for path in files]
    except Exception as e:
        log.info("Encoded prompts are not kept this time (%s: %s).", type(e).__name__, e)
        return make(prompts), len(prompts)
    missing = [i for i, text in enumerate(texts) if text is None]
    if missing:
        for i, text in zip(missing, make([prompts[i] for i in missing])):
            texts[i] = text
        try:
            for i in missing:
                write(files[i], texts[i])
            clean(os.path.dirname(files[0]))
        except Exception as e:                                       # a full disk
            log.info("The encoded prompt could not be kept (%s: %s).", type(e).__name__, e)
    return texts, len(missing)

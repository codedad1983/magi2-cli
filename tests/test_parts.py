"""Clips in pieces without a card: every layer runs on tensors without data, so wrong shapes, missing kernels and a wrong memory formula show. The bits are compared on a card, see card_check.py."""
import contextlib
import json
import sys
import weakref
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
torch.cuda.get_device_capability = lambda *a: (12, 0)
from engine import experts, files, kernels as k, model as M, parts as P, settings as S
from engine.layout import LAYERS, STREAMS, WIDTH

META = torch.device("meta")
READY = json.loads(zipfile.ZipFile(HERE / "engine/triton.zip").read("index.json"))


def launch(self, grid, args, warps, stages):
    key = k.triton_key(self.name, READY["roles"][self.name], args, warps, stages)[0].rsplit("|", 1)[0]
    assert key + "|any" in READY["kernels"] and key + "|even" in READY["kernels"], f"triton.zip has no {key}"


class Count(TorchDispatchMode):
    """Bytes of all tensors without data that exist at once."""
    def __init__(self):
        super().__init__()
        self.now, self.most, self.seen = 0, 0, set()

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        out = f(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if torch.is_tensor(t) and t.device == META and t.untyped_storage()._cdata not in self.seen:
                storage = t.untyped_storage()
                key, n = storage._cdata, storage.nbytes()
                self.seen.add(key)
                self.now += n
                self.most = max(self.most, self.now)
                weakref.finalize(storage, self.gone, key, n)
        return out

    def gone(self, key, n):
        self.seen.discard(key)
        self.now -= n


def copy(self, to, source):
    assert to.shape == source.shape
    self.copied += to.nbytes


def clip(tokens):
    video = (tokens - 428) // 920 * 920
    sizes = [video, 300, 128]
    empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=META)
    return NS(T=sum(sizes), V=video, A=300, S=video, sizes=sizes, grid=(video // 920, 23, 40), refs=[None, None], text=empty(128, STREAMS * WIDTH, dtype=torch.bfloat16), rope=empty(sum(sizes), 96), sparse=None,
              video=empty(48, video // 920, 23, 40), audio=empty(300, 64))


def one_step(tokens, piece=0, waiting=0, trouble=None):
    """(GB beside the trunk, bytes copied, the Parts)"""
    shapes = json.loads((HERE / "kernels/trunk_shapes.json").read_text())
    file = NS(tensor=lambda key: torch.empty(shapes[key][1], dtype=files.TYPES[shapes[key][0]], device=META))
    with Count() as count:
        parts = P.Parts(piece, waiting, META, lambda size: NS(data=torch.empty(size, dtype=torch.uint8), size=size, close=lambda: None)) if piece else None
        if trouble:
            parts.trouble = trouble
        m = object.__new__(M.Model)
        m.loras, m.device, m.text, m.energy, m.shuttle, m.parts = {}, META, {}, {}, None, parts
        m.embed = {n: tuple(file.tensor(f"pre_adapter.{n}_embedder.{x}") for x in ("weight", "bias")) for n in ("video", "audio")}
        m.final = [file.tensor(f"post_adapter.final_linear_{n}.weight") for n in ("video", "audio")]
        m.layers, c = {i: M.Layer(file, i, META) for i in range(LAYERS)}, clip(tokens)
        before, seen, ticks = count.now, [], []
        bank = lambda key: dict(data=None, where=None, level=None, side=None)
        (video, audio), = m.step([c], [(c.video, c.audio)], 1., 1., NS(saw=lambda layer, e: seen.append((layer, e.shape))), NS(get=bank, release=lambda: None), lambda: ticks.append(1))
        assert video.shape == c.video.shape and audio.shape == c.audio.shape and len(ticks) == LAYERS and seen == [(i, (16, 3, 256)) for i in range(36)]
        return (count.most - before) / 1e9, parts.copied if parts else 0, parts


nothing = lambda *a, **kw: None
k.Ready.launch, k.cuda, experts._module, P.Parts.copy = launch, lambda name: nothing, lambda device: nothing, copy
torch.cuda.device, torch.cuda.empty_cache, torch.cuda.synchronize = (lambda *a: contextlib.nullcontext()), nothing, nothing
torch.cuda.get_device_properties = lambda *a: NS(multi_processor_count=170)
experts.decode_planes = lambda *a: [torch.empty(s, dtype=t, device=META) for s, t in (((256, 4096, 512), torch.int8), ((256, 4096), torch.float32), ((256, 512, 2048), torch.int8), ((256, 512), torch.float32))]

whole, _, _ = one_step(31000)
assert abs(whole - S.work_gb(31000)) < .3, whole
for tokens, piece, waiting in ((31000, 8192, 0), (31000, 8192, 16384), (31000, 4096, 31000), (120000, 43008, 0), (120000, 16384, 120000)):
    gb, copied, parts = one_step(tokens, piece, waiting)
    formula = S.parts_gb(tokens, piece, waiting)
    assert -.6 < formula - gb < .8, (tokens, piece, waiting, gb, formula)
    assert (copied > 0) == (waiting > 0)
    print(f"{tokens:,} tokens in pieces of {piece:,}, {waiting:,} wait: {gb:.2f} GB, by the formula {formula:.2f}")

# the card's memory runs out: only that piece again, and after the second time the streams of the last piece wait in RAM
failed = []
def trouble(layer, tries):
    if layer == 5 and len(failed) < 2:
        failed.append(tries)
        raise torch.cuda.OutOfMemoryError("on purpose")
_, copied, parts = one_step(31000, 8192, 0, trouble)
assert failed == [0, 1] and parts.repeated == 2 and parts.waiting == 8192 and len(parts.rooms) == 1 and copied, (failed, parts.repeated, parts.waiting)
parts.close()
assert parts.ram_bytes == 0
def always(layer, tries): raise torch.cuda.OutOfMemoryError("on purpose")
try:
    one_step(31000, 8192, 0, always)
    raise SystemExit("an error that never ends must be reported")
except torch.cuda.OutOfMemoryError:
    pass
print("pieces: OK")

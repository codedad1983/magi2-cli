"""engine/forms.py on the card: a whole head of random codes in each form, the time of its decoding and the memory it takes, and the first experts against the processor.
About a minute, 6 GB of the card, no weights needed: python tests/forms_card.py"""
import sys
import time
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))
from engine import forms, one_size
sys.modules["tests.fake_card"] = types.ModuleType("tests.fake_card")                             # this time the card is real
sys.modules["tests.test_fixed_reuse"] = types.ModuleType("tests.test_fixed_reuse")
sys.modules["tests.test_fixed_reuse"].write_safetensors = None
from test_forms import STEM, model

REAL = torch.cuda.is_available()
DEVICE, COPIES = ("cuda", 128) if REAL else ("cpu", 1)


def head(kind, tensors, copies):
    """The parts of head 0 as they lie on the card, its segments, forms, side block and tables."""
    class File:
        path = "test"
        at = {key: (dtype, shape, 0, t.numel() * t.element_size()) for key, (dtype, shape, t) in tensors.items()}
        tensor = staticmethod(lambda key: tensors[key][2])
    pair = forms.layer(File, 2, one_size._name)[0]
    pieces, side, tables, at = [], [], [], 0
    for form, w in zip(pair, ("W_gate_up", "W_down")):
        for name, *_ in form.parts:
            key = f"{STEM}{w}.part_0.{name}" if kind == "NVFP4 parts" else f"{STEM}{w}.{name}" if name else STEM + w
            pieces.append(tensors[key][2][:forms.EXPERTS].contiguous().view(-1).view(torch.uint8).repeat(copies))
        tables.append([])
        for key in form.keys:
            dtype, shape, t = tensors[key]
            data = t.contiguous().view(-1).view(torch.uint8)
            tables[-1].append((at, at + len(data), dtype, shape))
            side.append(torch.nn.functional.pad(data, (0, -len(data) % 256)))
            at += len(side[-1])
    segments, data, at = [], [], 0
    for p in pieces:
        segments.append((0, 0, 0, 0, at, len(p)))
        data.append(torch.nn.functional.pad(p, (0, -len(p) % 256)))
        at += len(data[-1])
    return torch.cat(data), segments, pair, torch.cat(side) if side else torch.zeros(256, dtype=torch.uint8), tables


def main():
    forms.EXPERTS, bad = 2, []
    for kind in forms.DECODE:
        card, segments, pair, side, tables = head(kind, model(kind), 1)
        want = forms.decode(card, 0, segments, pair, side, tables)
        card, segments, pair, side, tables = head(kind, model(kind), COPIES)
        card, side = card.to(DEVICE), side.to(DEVICE)
        forms.decode(card, 0, segments, pair, side, tables)
        if REAL:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        before, start = torch.cuda.memory_allocated() if REAL else 0, time.perf_counter()
        for _ in range(3):
            got = None
            got = forms.decode(card, 0, segments, pair, side, tables)
        if REAL:
            torch.cuda.synchronize()
        took, room = (time.perf_counter() - start) / 3, (torch.cuda.max_memory_allocated() - before) / 1e9 if REAL else 0
        off = max((a[-len(b):].cpu().float() - b.float()).abs().max().item() for a, b in zip(got[::2], want[::2]))
        row = max(((a[-len(b):].cpu() - b).abs() / b.abs().clamp_min(1e-9)).max().item() for a, b in zip(got[1::2], want[1::2]))
        right = off <= 1 and row < 1e-4                                   # a rounding on the edge may fall to the other side
        print(f"{kind:12} {took * 1000:6.1f} ms per head, {took * 576:5.1f} s per step, {room:.2f} GB, largest difference {off:g} of 127, scales {row:.1e}{'' if right else '   WRONG'}", flush=True)
        bad += [] if right else [kind]
        del got, card, side
        if REAL:
            torch.cuda.empty_cache()
    print("all fine" if not bad else f"NOT RIGHT: {bad}")
    return bool(bad)


if __name__ == "__main__":
    with torch.inference_mode():
        sys.exit(main())

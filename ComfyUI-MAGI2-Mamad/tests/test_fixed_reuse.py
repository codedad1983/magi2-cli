"""CPU fixed-rate retention checks. Run with python tests/test_fixed_reuse.py.

Set MAGI2_READER=python on systems without the bundled native reader.
"""
import json
import math
import random
import sys
import tempfile
import time
import weakref
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests.fake_card  # noqa: F401
from engine import entropack, experts, loader as L, one_size, qtip
from tests.test_entropack_decode import _make_raw_slab

HEADS = 16
MATRICES = (("W_gate_up", 2, 64), ("W_down", 1, 128))


def write_safetensors(path, tensors, meta=None):
    header, data = {"__metadata__": meta} if meta else {}, bytearray()
    for key, (dtype, shape, raw) in tensors.items():
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + data)


def qtip_fixture(path):
    rng = random.Random(17)
    tables, weights = {}, {}
    expected = [[] for _ in range(HEADS)]
    for matrix, rows, width in MATRICES:
        parts = []
        for name, dtype, shape, item, tensors in (
            ("weight", "U8", (4096, rows, width // 4), 1, weights),
            ("weight_s_rel", "F8_E4M3", (4096, rows, width // 64), 1, weights),
            ("weight_s_channel", "F32", (4096, rows), 4, weights),
            ("weight_codebook_qtip", "F32", (1024, 2), 4, tables),
        ):
            raw = rng.randbytes(math.prod(shape) * item)
            tensors[one_size._name(2, matrix, name)] = dtype, shape, raw
            if tensors is tables:
                parts.append([raw] * HEADS)
            else:
                step = len(raw) // HEADS
                parts.append([raw[i:i + step] for i in range(0, len(raw), step)])
        for head, pieces in zip(expected, zip(*parts)):
            head.append(pieces)

    # Put tables first so the final weight piece needs the partial page at EOF.
    write_safetensors(path, tables | weights)
    return expected


def entropack_fixture(path):
    rng = random.Random(18)
    tensors, meta = {}, {}
    expected = [[] for _ in range(HEADS)]
    for matrix, rows, width in MATRICES:
        name = f"block.layers.2.mlp.moe_mlp.{matrix}"
        shape, chunks = [64 * rows, width], []
        for i in range(64):
            data = bytearray(rng.randbytes(2 * math.prod(shape)))
            raw = _make_raw_slab(torch.frombuffer(data, dtype=torch.bfloat16).view(shape))
            tensors[f"{name}.ep_slab_{i:03d}"] = "U8", [len(raw)], raw
            chunks.append(dict(bytes=len(raw), target_bpp=16., dtype="bfloat16", shape=shape,
                               orig_shape=[64, rows, width], experts=[64 * i, 64 * (i + 1)]))
            expected[i // 4].append(raw)
        meta[name] = dict(kind="moe_entropack", orig_shape=[4096, rows, width], chunk_experts=64, chunks=chunks)
    write_safetensors(path, tensors, dict(entropack_meta=json.dumps(meta), entropack_format="magi2_entropack_v2"))
    return expected


def qtip_bytes(gate, down, rate):
    assert rate == 2
    return [tuple(bytes(t.flatten().view(torch.uint8).tolist()) for t in matrix) for matrix in (gate, down)]


def entropack_bytes(gate, down, _gate_specs, _down_specs):
    return [bytes(t.tolist()) for t in (*gate, *down)]


def clip(loader, card_gb, expected, kept=None):
    bits = loader.index["bits"]
    plan = L.Plan([bits], torch.ones(1, HEADS), torch.ones(1, 3), [bits] * 2)
    loader.start(plan, 2, card_gb)
    deadline = time.monotonic() + 10

    def check():
        assert time.monotonic() < deadline, "Timed out waiting for an expert head"

    try:
        if kept is not None:
            assert loader.card is kept()
        for step in range(2):
            for h, want in enumerate(expected):
                bank = loader.get((2, h), check)
                assert bank["decode"]() == want, (step, h)
                loader.release()
    finally:
        loader.stop(keep=True)
    assert loader.finished and not loader.reads.flying
    return loader.per_step


def check_reuse(loader_type, index, expected):
    loader = loader_type(index, 0, device="cpu", threads=2, heads=HEADS)
    try:
        card_gb = (sum(index.get("slots", [loader.slot_bytes] * HEADS)) + 1) / 1e9
        cold = clip(loader, card_gb, expected)
        assert cold[0] > 0 and cold[1] == 0, cold
        assert loader.kept is not None
        kept = weakref.ref(loader.kept)
        warm = clip(loader, card_gb, expected, kept)
        assert warm == [0, 0], warm
        assert loader.kept is not None and loader.kept is kept()
        loader.let_go()
        assert loader.kept is None and kept() is None
        reloaded = clip(loader, card_gb, expected)
        assert reloaded == cold, (reloaded, cold)
    finally:
        loader.close()
    check_other_share(loader_type, index, expected)


def check_other_share(loader_type, index, expected):
    """Another LoRA or length changes the card's share. What lies in RAM must stay there, and every byte must still be right."""
    slot, whole = max(index["slots"]), sum(index["slots"])
    loader = loader_type(index, whole * .5 / 1e9, device="cpu", threads=2, heads=HEADS)
    try:
        clip(loader, 6.1 * slot / 1e9, expected)
        ram = {k: (r.start, r.size) for k, r in loader.regions.items() if not r.on_card}
        held, before = sum(size for _, size in ram.values()), len(loader.regions) - len(ram)
        assert before >= 4 and held
        for share in (4.1, 5.1, 2.1):
            read = clip(loader, share * slot / 1e9, expected)
            now = {k: (r.start, r.size) for k, r in loader.regions.items() if not r.on_card}
            assert now == ram and read[0] <= whole - held + 2 * L.PAGE * 8 * HEADS, (share, read, whole, held)
            assert sum(r.size for r in loader.regions.values() if r.on_card) <= loader.card_bytes
        for _ in range(12):                                          # a part of the card stays unused: after some clips it is worth dividing again
            if clip(loader, 5.1 * slot / 1e9, expected) and sum(r.on_card for r in loader.regions.values()) > 3:
                break
        else:
            raise AssertionError("The card's share stays unused forever")
        clip(loader, 14.1 * slot / 1e9, expected)                    # much more of the card: now it pays off to divide everything again
        assert sum(r.on_card for r in loader.regions.values()) > before
        clip(loader, 0., expected)
        assert not any(r.on_card for r in loader.regions.values())
        loader.warm(L.Plan([index["bits"]], torch.ones(1, HEADS), torch.ones(1, 3), [index["bits"]] * 2), 3.1 * slot / 1e9, lambda: True)
        clip(loader, 3.1 * slot / 1e9, expected)
        loader.stop()
    finally:
        loader.close()


def test_fixed_reuse():
    with (tempfile.TemporaryDirectory() as root, patch.object(one_size, "LAYERS_WITH", [2]),
          patch.object(one_size, "MATRICES", MATRICES), patch.object(L, "unused_ram", return_value=0),
          patch.object(L, "UNIT", 4096), patch.object(one_size, "UNIT", 4096), patch.object(entropack, "UNIT", 4096)):          # the made-up heads are small
        path = Path(root) / "qtip.safetensors"
        expected = qtip_fixture(path)
        with patch.object(qtip, "decode_qtip", qtip_bytes):
            check_reuse(one_size.OneSizeLoader, one_size.read_index(path), expected)
        path = Path(root) / "entropack.safetensors"
        expected = entropack_fixture(path)
        with patch.object(experts, "decode_entropack", entropack_bytes):
            check_reuse(entropack.Loader, entropack.read_index(path), expected)


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_fixed_reuse()
    print("QTIP and EntroPack retention, zero warm reads and full reads after eviction passed.")

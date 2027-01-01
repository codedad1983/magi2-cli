"""CPU checks for EntroPack trunk layout, selective loading and the activation basis."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.entropack_trunk import Trunk, rotate_int8
from engine.trunk import layer_sizes


def test_rotation():
    w = torch.randn(2, 3, 512, generator=torch.Generator().manual_seed(7))
    w[0, 0].zero_()
    q, s = rotate_int8(w)
    assert q.shape == w.shape and q.dtype == torch.int8
    assert s.shape == w.shape[:-1] and s.dtype == torch.float32
    assert not q[0, 0].any() and s.isfinite().all()
    # Apply the engine's four butterfly stages in reverse to recover the original rows.
    x = (q.float() * s[..., None]).view(-1, 4, 4, 4, 4)
    for axis in (4, 3, 2, 1):
        x = .5 * x.sum(axis, keepdim=True) - x.flip(axis)
    assert (x.view_as(w) - w).square().mean().sqrt() < .012


def test_load():
    key = "block.layers.0.attention.linear_qkv.weight"
    raw, scale, slab = "pre_adapter.video_embedder.weight", key + "_scale", key + ".ep_slab_000"
    router = "block.layers.2.mlp.moe_mlp.router.weight"
    shape = [6, 256]
    info = dict(shape=shape, dtype="bfloat16", bytes=11, target_bpp=6.)
    data = {raw: torch.arange(8).float(), slab: torch.arange(11, dtype=torch.uint8), router: torch.ones(8)}
    meta = {key: dict(kind="linear_entropack", orig_shape=shape, chunks=[info]), raw: dict(kind="raw"),
            router: dict(kind="raw"), "block.layers.2.mlp.moe_mlp.W_down": dict(kind="moe_entropack")}
    at = {raw: ("F32", [8], 32, 32), slab: ("U8", [11], 64, 11), router: ("F32", [8], 75, 32)}
    reads, calls = [], []
    codes, scales = torch.arange(6 * 256, dtype=torch.int8).reshape(shape), torch.arange(6).float()

    def load(device, check, keys):
        reads.extend(keys)
        return {k: data[k] for k in keys}

    def decode(payload, dims, chunk):
        assert torch.equal(payload.cpu(), data[slab]) and dims == shape and chunk == info
        calls.append(slab)
        return codes, scales

    file = SimpleNamespace(at=at, parts=[], meta=meta, load=load, tensor=data.__getitem__)
    with patch.dict(sys.modules, {"engine.entropack": SimpleNamespace(Files=lambda path: file, decode_matrix=decode, prepare=lambda *_: None)}):
        trunk = Trunk("test")
        assert set(trunk.at) == {key, scale, raw, router}
        assert layer_sizes(trunk)[0] == 6 * 256 + 256 and layer_sizes(trunk)[2] == 256
        got = trunk.load("cpu", most=1)
        assert reads == [raw, slab, router] and calls == [slab]
        assert torch.equal(got.tensor(key), codes) and torch.equal(got.tensor(scale), scales)
        assert got.tensor(raw) is data[raw] and got.tensor(router) is data[router]
        dest = {scale: torch.empty(24, dtype=torch.uint8)}
        trunk.load("cpu", keys=dest, place=dest.__getitem__)
        assert torch.equal(dest[scale].view(torch.float32), scales)
        assert torch.equal(trunk.tensor(key), codes) and torch.equal(trunk.tensor(raw), data[raw])
        info["bytes"] += 1
        try:
            Trunk("test")
        except ValueError as exc:
            assert key in str(exc)
        else:
            raise AssertionError("accepted a truncated matrix")


if __name__ == "__main__":
    test_rotation()
    test_load()
    print("ok")

"""How many keys Mamad-Attn reads in long clips: between two noise levels of the table a straight line, so never fewer than at the level below, and the same numbers in both versions.
Also: frames.decode() and frames.pieces() keep nothing for a training."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if len(sys.argv) > 1 and os.path.isdir(os.path.join(sys.argv[1], "comfy")):
    sys.path.insert(0, sys.argv[1])
    from comfy.cli_args import args
    args.cpu = True
import importlib, types                                              # noqa: E401
pack = types.ModuleType("pack"); pack.__path__ = [ROOT]; sys.modules["pack"] = pack
engine = types.ModuleType("pack.engine"); engine.__path__ = [os.path.join(ROOT, "engine")]; sys.modules["pack.engine"] = engine
new, old = (importlib.import_module("pack.engine." + n) for n in ("mamad", "mamad05"))

for M in (new, old):
    M.shares(0., 2, M.LONG)
    kept = M._shares[M.LONG]
    levels = kept["levels"].tolist()
    assert levels == sorted(levels) and len(levels) == 3
    for j, layer in enumerate(kept["layers"].tolist()):
        for i, level in enumerate(levels):                           # at a level: its own numbers, bit for bit
            assert all(torch.equal(a, kept[n][i, j]) for a, n in zip(M.shares(level, layer, M.LONG), ("read", "chosen")))
        for level in (.05, .5, .7, .759, .84, .871, .897, .92):
            i = next(i for i, v in enumerate(levels) if v > level)
            for a, n in zip(M.shares(level, layer, M.LONG), ("read", "chosen")):
                low, high = kept[n][i - 1, j], kept[n][i, j]
                assert a.shape == (64,) and (a >= torch.minimum(low, high) - 1e-6).all() and (a <= torch.maximum(low, high) + 1e-6).all(), (layer, level, n)
                assert torch.allclose(a, low + (high - low) * (level - levels[i - 1]) / (levels[i] - levels[i - 1]), atol=1e-6)
        assert all(torch.equal(a, kept[n][2, j]) for a, n in zip(M.shares(1., layer, M.LONG), ("read", "chosen")))
    near, far = M.shares(.871, 20, M.LONG)[1].mean(), M.shares(.73, 20, M.LONG)[1].mean()
    assert near > 2 * far, (near, far)
    short = M.shares(.3, 20)
    assert all(torch.equal(a, b) for a, b in zip(short, M.shares(.9, 20)))          # short clips have one level
assert all(torch.equal(a, b) for l in (.5, .8, .9) for a, b in zip(new.shares(l, 18, new.LONG), old.shares(l, 18, old.LONG)))

if len(sys.argv) > 1:
    from pack.engine import frames
    seen, usual = [], frames.fits_here
    frames.fits_here = lambda vae, z: seen.append(torch.is_inference_mode_enabled())
    try:
        frames.decode(types.SimpleNamespace(decode=lambda z: torch.zeros(1, 1, 2, 2, 3)), torch.zeros(1, 48, 1, 1, 1))
    finally:
        frames.fits_here = usual
    assert seen == [True], seen
print("good")

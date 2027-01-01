"""experts_per_token, without a card: with 7 or 6 instead of 8, each part of the clip goes to its best experts, their weights add up to the same, and 8 is computed as before."""
import json
import os
import sys
import zipfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import estimate, kernels as k, settings as S
from engine.session import OPTIONS, _top_k

gen = torch.Generator().manual_seed(3)
router, bias = torch.randn(4096, 512, generator=gen) / 16, torch.randn(4096, generator=gen) / 10
for T in (1, 33, 90):
    src = torch.randn(T, 16, 512, generator=gen)
    score = torch.sigmoid(torch.einsum("thk,hek->the", src, router.view(16, 256, 512)))
    for n in (8, 7, 6):
        tokens, weights, counts = k.route_all(src, router, bias, 5.16, n)
        assert tokens.shape == weights.shape == (16, T * n) and counts.shape == (16, 256) and (counts.sum(1) == T * n).all()
        want = torch.zeros_like(score)
        at = (score + bias.view(16, 256)).topk(n, 2).indices
        want.scatter_(2, at, score.gather(2, at))
        want *= 5.16 / want.sum(2, keepdim=True)
        got = torch.zeros_like(score)
        for h in range(16):
            expert = torch.arange(256).repeat_interleave(counts[h])
            got[tokens[h], h, expert] = weights[h]
            same = expert[1:] == expert[:-1]
            assert (tokens[h][1:][same] > tokens[h][:-1][same]).all()              # an expert gets its parts in the order of the clip
        assert (got - want).abs().max() < 1e-5 and (got.sum(2) - 5.16).abs().max() < 1e-4, (T, n)
    assert all(torch.equal(a, b) for a, b in zip(k.route_all(src, router, bias, 5.16), k.route_all(src, router, bias, 5.16, 8)))
for wrong in (0, 9, True, 7.5):
    try:
        k.route_all(src, router, bias, 5.16, wrong)
        raise SystemExit(f"{wrong} was taken")
    except ValueError:
        pass
print("each part goes to its best experts, and their weights add up to the same")

assert OPTIONS["top_k"] == 8 and _top_k(None) == 8 and _top_k("7") == 7 and _top_k(6) == 6
for wrong in ("many", 0, 9, True):
    try:
        _top_k(wrong)
        raise SystemExit(f"{wrong} was taken")
    except S.SetupError as e:
        assert "experts_per_token" in str(e)

at = lambda **more: estimate.card_seconds(None, 0, 30814, 30464, None, **more)[0]
assert at() == at(top_k=8) > at(top_k=7) > at(top_k=6) > .5 * at()
print("seconds of the card per step with 8, 7 and 6:", *(round(at(top_k=n), 2) for n in (8, 7, 6)))

for name in ("triton.zip", "triton.sm86.zip", "triton.sm80.zip", "triton.sm90.zip"):                  # the kernels are there for every card
    with zipfile.ZipFile(os.path.join(ROOT, "engine", name)) as z:
        index = json.loads(z.read("index.json"))
        for kernel in ("_route_tk_k", "_hist_tk_k", "_scatter_tk_k"):
            assert kernel in index["roles"], (name, kernel)
            some = [v for key, v in index["kernels"].items() if key.startswith(kernel + "|")]
            assert len(some) == 2 and all(v["file"] in z.namelist() for v in some), (name, kernel)
print("experts per token: all good")

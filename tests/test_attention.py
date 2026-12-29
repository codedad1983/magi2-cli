"""The attention node without a card: which steps and layers use the cheaper attention, for one clip, several with different choices, given frames, and samplers with two passes per step. python tests/test_attention.py"""
import os, sys, types
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import sparse as S, steps
from engine.layout import LAYERS

calls = []
real, S.rehearse = S.rehearse, lambda choice, device: None                                 # the trial run needs a card
S.attention = lambda layer, x, clip: calls.append((clip.name, clip.sparse.step, layer.i, "cheap")) or x
full = lambda layer, x, clip: calls.append((clip.name, clip.sparse.step, layer.i, "full")) or x
levels = steps.schedule()[0]


def clip(name, choice, refs=(None, None), sizes=(640, 100, 28)):
    return S.give(types.SimpleNamespace(name=name, sizes=list(sizes), rope=torch.zeros(sum(sizes), 96), refs=refs, sparse=None), choice, levels)


def passes(clips, some):
    calls.clear()
    for t in some:
        for c in clips:
            c.sparse.begin(t)
        for i in range(LAYERS):
            for c in clips:
                c.sparse(types.SimpleNamespace(i=i), None, c, full)
    return {(n, s): sum(1 for a in calls if a[:2] == (n, s) and a[3] == "cheap") for n, s in {a[:2] for a in calls}}


a, b = clip("a", S.Choice("spark", keep=.3)), clip("b", S.Choice("sol", tau=.9, first=3, last=5, full_layers=(0,)))
r = passes([a, b], levels[:-1])
assert [r["a", i] for i in range(1, 17)] == [0] * 6 + [36] * 10 and [r["b", i] for i in range(1, 17)] == [0, 0, 39, 39, 39] + [0] * 11
assert {x[2] for x in calls if x[0] == "a" and x[3] == "full" and x[1] == 9} == {0, 1, 38, 39}
frames = torch.full((640,), levels[8]); frames[:40] = 0                                     # a given frame is clean in every step
assert passes([a], [frames]) == {("a", 9): 36}
assert passes([a], [levels[7], levels[8]])[("a", 8)] == 36                                    # a sampler with a second pass at the next level
assert passes([a], [(levels[7] + levels[8]) / 2]) == {("a", 8): 36}                             # and one between two levels
assert clip("c", None).sparse is None and clip("d", S.Choice("full")).sparse is None
heard = []; S.log.warning = lambda text, *more: heard.append(text % more)
clip("e", S.Choice("spark"), refs=(torch.zeros(8, 48), None)); assert len(heard) == 1 and "references" in heard[0]
assert S.layers("0, 1, 38-39") == (0, 1, 38, 39)
import json, zipfile                                                                       # a kernel that is missing is named before anything starts
sys.modules["comfy_kitchen"] = types.SimpleNamespace(sol_attn_is_available=lambda *a: True, sol_attn=None)
old_ready, S.k.ready = S.k.ready, lambda: True
for card, name in (("RTX 50", "triton.zip"), ("RTX 30 and 40", "triton.sm86.zip")):
    S.k.cards = lambda card=card: card
    assert S.ready("cpu") is None, S.ready("cpu")
    keep, S.KERNELS = S.KERNELS, S.KERNELS + ("_none|1",)
    assert name in S.ready("cpu") and "_none|1" in S.ready("cpu"); S.KERNELS = keep


def broken(*a):
    raise RuntimeError("triton.zip has no kernel x")


from engine.settings import SetupError
S.attention, torch.cuda.empty_cache = broken, lambda: None
try:
    real(S.Choice("spark"), "cpu"); raise SystemExit("a broken kernel was not noticed")
except SetupError as e:
    assert "No step was made" in str(e) and "no kernel x" in str(e)
S.attention = lambda layer, x, clip: x
real(S.Choice("spark"), "cpu"); S.attention = broken; real(S.Choice("spark"), "cpu")          # once per setting
print("the attention node: steps, layers, several clips, given frames and samplers with more passes are right")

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
# Mamad-Attn: our kernels, plain PyTorch on other cards, full attention for a layer without room and after an error
from engine import mamad, mamad_any
S.torch.cuda.empty_cache = lambda: None
seen, room, bad = [], set(), {"own": set(), "plain": set()}


def way(name):
    def own(layer, x, clip):
        at = (clip.sparse.step, layer.i)
        if at in room:
            raise torch.cuda.OutOfMemoryError("made up")
        if at in bad[name]:
            raise RuntimeError("a kernel is missing")
        seen.append((name, *at)); clip.sparse.shares.append(torch.tensor(.05)); return x
    return own


mamad.attention, mamad_any.attention, mamad.ready, mamad.card = way("own"), way("plain"), lambda device: None, lambda: 30
told, S.log.info = [], lambda text, *more: told.append(text % more)
q = clip("r", S.Choice("mamad"), refs=(torch.zeros(8, 48), None)); assert q.sparse is None and "references" in q.attention_note
two = types.SimpleNamespace(name="t", sizes=[640, 100, 28], rope=torch.zeros(768, 96), refs=(None, None), sparse=None)
assert S.give(two, S.Choice("mamad"), levels, 2).sparse is None and "several clips" in two.attention_note
note = lambda method, **more: clip("n", S.Choice(method, **more)).attention_note
assert "Mamad-Attn 0.3 from step 1 to 16, first step chosen" in note("mamad", first=0) and "from step 7 to 16, first step chosen" in note("spark", first=0) and "from step 7 to 16 (" in note("spark")
assert "Lower first_step" in note("spark", first=17) and "last_step 3" in note("sol", last=3) and "plain" not in note("mamad") and "full attention is faster" in note("mamad") and "faster" not in note("spark")
m = clip("m", S.Choice("mamad", first=0)); room.add((2, 5)); heard.clear()
passes([m], levels[:3])
assert len(seen) == 3 * 36 - 1 and {a[0] for a in seen} == {"own"} and ("m", 2, 5, "full") in calls and not heard and sum("no room" in t for t in told) == 1, (len(seen), heard, told)
bad["own"].add((4, 10)); seen.clear(); passes([m], levels[3:6])
assert len(seen) == 8 and {a[0] for a in seen} == {"own"} and len(heard) == 1 and "step 4, layer 10" in heard[0] and "a kernel is missing" in heard[0], (seen, heard)
assert "28 more after an error" in " ".join(told) and "computed no layer" in told[-1], told
mamad.ready = lambda device: "no RTX 50"; assert "plain PyTorch" in note("mamad") and clip("n", S.Choice("mamad")).sparse.plain
m = clip("p", S.Choice("mamad")); seen.clear(); heard.clear(); passes([m], levels[:1])
assert len(seen) == 0 and not heard, (len(seen), heard)                                       # first_step 7
m = clip("p", S.Choice("mamad", first=1)); bad["plain"].add((2, 3)); passes([m], levels[:2])
assert len(seen) == 36 + 1 and {a[0] for a in seen} == {"plain"} and "step 2, layer 3" in heard[0] and "plain PyTorch" in " ".join(told), (len(seen), heard)
print("Mamad-Attn: our kernels, plain PyTorch on older cards, full attention without room and after an error")
print("the attention node: steps, layers, several clips, given frames and samplers with more passes are right")

"""The attention node without a card: which steps and layers use the cheaper attention, for one clip, several with different choices, given frames, and samplers with two passes per step. python tests/test_attention.py"""
import math, os, sys, types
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


def clip(name, choice, refs=(None, None), sizes=(2560, 100, 28), grid=None, behind=0, **more):      # behind: tokens of references
    return S.give(types.SimpleNamespace(name=name, V=sizes[0] - behind, sizes=list(sizes), grid=grid or (10, 1, sizes[0] // 10), rope=torch.zeros(sum(sizes), 96), refs=refs, sparse=None), choice, levels, **more)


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
frames = torch.full((2560,), levels[8]); frames[:40] = 0                                     # a given frame is clean in every step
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
chip = [None]; torch.cuda.get_device_capability = lambda *a: chip[0]
for chip[0], name in (((12, 0), "triton.zip"), ((8, 9), "triton.sm86.zip"), ((8, 6), "triton.sm86.zip"), ((8, 0), "triton.sm80.zip"), ((9, 0), "triton.sm90.zip")):
    assert S.ready("cpu") is None, S.ready("cpu")
    keep, S.KERNELS = S.KERNELS, S.KERNELS + ("_none|1",)
    assert name in S.ready("cpu") and "_none|1" in S.ready("cpu"); S.KERNELS = keep


def broken(*a):
    raise RuntimeError("triton.zip has no kernel x")


S.attention, torch.cuda.empty_cache = broken, lambda: None
assert "no kernel x" in real(S.Choice("spark"), "cpu"), "a broken kernel was not noticed"
S.attention = lambda layer, x, clip: x
real(S.Choice("spark"), "cpu"); S.attention = broken; real(S.Choice("spark"), "cpu")          # once per setting
# Mamad-Attn: our kernels, plain PyTorch on other cards, full attention for a layer without room and after an error
from engine import mamad, mamad05, mamad_any
torch.manual_seed(0)                                                                         # the first frame, sound and text are exact, the rest is not
T, V, first, h, plain = 2700, 2560, 384, 11, mamad_any._swap
q, key, v = (torch.randint(-90, 90, (n, 2816, 128), dtype=torch.int8) for n in (64, 8, 8))
packed = [q, torch.full((64, 2816), .012), key, torch.full((8,), .012), v, torch.full((8,), .01), torch.zeros(64, 2816)]
gate, sinks, few = torch.randn(T, 64), torch.randn(64), torch.full((64,), .01)
got, was = [mamad_any.run(packed, sinks, T, V, gate, few, few, first=n)[0].view(T, 64, 128)[:, h].float() for n in (first, 0)]
scores = torch.cat([q[h, :T].float() @ plain(key[h // 8])[:T].float().T * (.012 * .012 / 128 ** .5), sinks[h].expand(T, 1)], 1)
want = scores.softmax(1)[:, :-1] @ (plain(v[h // 8])[:T].float() * .01) * gate[:, h].sigmoid()[:, None]
off = lambda x, a, b: float((x[a:b] - want[a:b]).norm() / want[a:b].norm())
assert off(got, 0, first) < .02 and off(got, V, T) < .02 and off(was, 0, first) > .05 and torch.equal(got[first:], was[first:]), (off(got, 0, first), off(got, V, T), off(was, 0, first))
for V in (128, 384, 896, 1984):                                                                # the smallest clips
    size, small = V + 140, [packed[0][:, :V + 192], packed[1][:, :V + 192], packed[2][:, :V + 192], *packed[3:4], packed[4][:, :V + 192], *packed[5:6], packed[6][:, :V + 192]]
    a, b = (mamad_any.run(small, sinks, size, V, gate[:size], some, some)[0].view(size, 64, 128)[:, h].float() for some in (torch.full((64,), .05), torch.ones(64)))
    assert bool(torch.isfinite(a).all()) and torch.equal(a[V:], b[V:]) and float((a - b).norm() / b.norm()) < .5, V
print("Mamad-Attn: the first latent frame is exact")
S.torch.cuda.empty_cache = lambda: None
seen, room, bad = [], set(), {"own": set(), "plain": set()}


plain_way = mamad_any.attention
def way(name):
    def own(layer, x, clip):
        at = (clip.sparse.step, layer.i)
        if at in room:
            raise torch.cuda.OutOfMemoryError("made up")
        if at in bad[name]:
            raise RuntimeError("a kernel is missing")
        seen.append((name, *at)); clip.sparse.shares.append(torch.tensor(.05)); return x
    return own


mamad.attention, mamad05.attention, mamad_any.attention, mamad.ready, mamad.card = lambda *a: 1 / 0, way("own"), way("plain"), lambda device: None, lambda: 30
told, S.log.info = [], lambda text, *more: told.append(text % more)
from engine.report import Changed, text
q = clip("r", S.Choice("mamad"), refs=(torch.zeros(8, 48), None)); assert q.sparse and "ot tested" not in q.attention_note and not isinstance(q.attention_note, Changed)
q = S.give(types.SimpleNamespace(name="s", V=2560, sizes=[2560, 100, 28], rope=torch.zeros(2688, 96), refs=(None, None), sparse=None), S.Choice("mamad"), levels, 3, "Clip 2: "); assert q.sparse.name == "Clip 2: " and "ot tested" not in q.attention_note
assert "Not tested yet with cfg above 1." in clip("t", S.Choice("mamad"), refs=(None, torch.zeros(8, 64)), together=2, cfg=True).attention_note
q = clip("u", S.Choice("mamad"), sizes=(100, 100, 28)); assert q.sparse is None and isinstance(q.attention_note, Changed) and "128" in q.attention_note and (S.LEAST, S.SMALLEST) == (mamad.LEAST, mamad.SMALLEST)
q = clip("u", S.Choice("mamad"), sizes=(2000, 100, 28)); assert q.sparse.plain and "plain PyTorch" in q.attention_note
q = clip("u", S.Choice("mamad", first=17)); assert isinstance(q.attention_note, Changed)
note = lambda method, **more: clip("n", S.Choice(method, **more)).attention_note
assert f"{S.named(S.Choice('mamad'))} from step 7 to 16, all pairs in layers 0, 1, 38, 39." in note("mamad", first=0) and "from step 7 to 16, 30% of the blocks, all" in note("spark", first=0)
# the node: automatic values come from one table, set ones win, and the report names both
from engine.layout import BEST
import itertools
plain = lambda c: {k: v for k, v in vars(c).items() if k != "typed"}
chosen = lambda *a, **k: S._start(S.choose(*a, **k), 16)[1]
assert set(BEST) == {m.partition(" 0")[0] for m in S.METHODS} - {"full"}
for method, row in BEST.items():
    c = S.choose(method)
    typed = S.choose(method, *(row.get(n, d) for n, d in (("tau", .9), ("tau_noise", 0.), ("keep", .3), ("extra_tokens", 256))), 0, 10000, ", ".join(map(str, row["full_layers"])))
    assert plain(c) == plain(typed) and c.typed == () and S._start(c, 16)[0] == (1 if method in S.other_attention.METHODS else 7) == S._start(typed, 16)[0] and chosen(method).endswith(" (automatic)."), (c, typed)
    for tau, noise, share, extra, first, some in itertools.product((.9, -1.5, .01), (0., .4), (.3, .01, 1.), (256, 0), (0, 1, 7), ("0, 1, 38, 39", "", "0-3")):          # a workflow of 2.3.1
        assert plain(S.choose(method, tau, noise, share, extra, first, 10000, some)) == plain(S.Choice(method, tau, noise, share, extra, first, 10000, S.layers(some)))
assert chosen("spark") == "Attention: spark from step 7 to 16, 30% of the blocks, all pairs in layers 0, 1, 38, 39 (automatic)."
assert chosen("spark", keep=.2) == "Attention: spark from step 7 to 16, 20% of the blocks, all pairs in layers 0, 1, 38, 39 (keep set in the node, the rest automatic)."
assert chosen("sol", tau=1.2, tau_noise=.5, extra_tokens=64) == "Attention: sol from step 7 to 16, tau 0.5 at pure noise to 1.2, 64 extra tokens, all pairs in layers 0, 1, 38, 39 (tau, tau_noise and extra_tokens set in the node, the rest automatic)."
assert chosen("mamad", keep=.2, full_layers="") == f"Attention: {S.named(S.Choice('mamad'))} from step 7 to 16, all pairs in no layer (full_layers set in the node, the rest automatic). keep does nothing with mamad."
assert chosen("spark", keep=.2, first_step=1, last_step=9, full_layers="5").endswith("from step 1 to 9, 20% of the blocks, all pairs in layers 5 (keep, first_step, last_step and full_layers set in the node).")
# tau_noise follows the clip's own noise schedule, and a clip with a LoRA and few steps can start earlier
from engine.layout import first_step
q = clip("shift", S.Choice("spark adaptive", tau=1.2, tau_noise=.4, shift=3.)).sparse; q.level = .75
assert q.shift == 3. and abs(q.tau() - (1.2 - .8 * .5 ** 4)) < 1e-9 and S.Choice("sol").shift == 7. == clip("shift", S.Choice("sol")).sparse.shift
assert all(first_step(m, n, True) == first_step(m, n) for m in BEST for n in range(1, 40)) and [first_step("mamad", n, True) for n in (6, 8, 16)] == [3, 4, 7]
with_lora = lambda steps, **k: S._start(S.replace(S.choose("mamad", **k), lora=True), steps)
assert with_lora(8)[0] == 4 and with_lora(8)[1].endswith("(automatic).") and [with_lora(8, first_step=n)[0] for n in (1, 2, 7)] == [1, 2, 7]
kept_row, BEST["mamad"] = BEST["mamad"], {**BEST["mamad"], "lora": (9, 2)}          # the switch in that row
assert [first_step("mamad", n, True) for n in (1, 6, 9, 10)] == [1, 2, 2, 5] and with_lora(8)[1].endswith("(automatic). With a LoRA and up to 9 steps, Mamad-Attn starts at step 2.") and with_lora(8, first_step=3)[0] == 3
BEST["mamad"] = kept_row
import importlib
pack = sys.modules["pack"] = types.ModuleType("pack"); pack.__path__ = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
box = importlib.import_module("pack.attention_node").MAGI2HomeAttention.INPUT_TYPES()["required"]
first = {name: more[0].get("default") if more else kind[0] for name, (kind, *more) in box.items() if name not in ("model", "method")}
first["extra_tokens"] = box["extra_tokens"][0][0]
assert list(box) == ["model", "method", "tau", "tau_noise", "keep", "extra_tokens", "first_step", "last_step", "full_layers"] and box["method"][0] == list(S.METHODS)          # saved workflows go by the order
assert all(S.choose(method, **first).typed == () for method in BEST) and all(box[name][1]["advanced"] for name in first), first
assert set(box["extra_tokens"][0]) == {"auto", 0, 64, 128, 192, 256}
import json, re
page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "fold.js"), encoding="utf-8").read()
shown = json.loads(re.search(r"const USED = (\{.*?\n\});", re.sub(r" +//.*", "", page), re.S)[1])                      # the page shows an input for exactly the methods that use it
always = ["first_step", "last_step", "full_layers"]
assert shown == {m: [n for n in first if m != "full" and (n in always or n in BEST[m.partition(" 0")[0]])] for m in S.METHODS}, shown
assert all(f"({auto}: " in box[name][1]["display_name"] and box[name][1]["default"] == auto for name, auto in (("tau", 0), ("tau_noise", -1), ("keep", 0), ("first_step", 0), ("last_step", 10000)))
names = [n for n in box if n != "model"]          # workflows store values by position: those of 2.3.0, 2.4.0 and 2.5.0
for row, want in ((["full", .9, 0., .3, 256, 0, 10000, "0, 1, 38, 39"], None),                                         # 2.3.0
                  (["full", 0., -1., 0., "auto", 0, 10000, "auto"], None),                                           # 2.4.0 and 2.5.0
                  (["mamad", 0., -1., 0., "auto", 2, 10000, "auto"], S.Choice("mamad", .9, 0., .3, 256, 2)),           # 30 seconds, 2.4.0 and 2.5.0
                  (["mamad 0.7", 0., -1., 0., "auto", 0, 10000, "auto"], S.Choice("mamad", .9, 0., .3, 256, 0, full_layers=() if S.OUTER else (0, 1, 38, 39), version="0.7")),
                  (["sol", .9, 0., .3, 256, 0, 10000, "0, 1, 38, 39"], S.Choice("sol", .9, 0., .3, 256, 0)),           # 2.3.0 with another method
                  (["spark", 0., -1., 0., "auto", 0, 10000, "auto"], S.Choice("spark", .9, 0., .3, 256, 0))):
    for name, value in zip(names, row, strict=True):
        kind = box[name][0]
        assert value in kind if isinstance(kind, list) else isinstance(value, str) if kind == "STRING" else box[name][1]["min"] <= value <= box[name][1]["max"], (name, value)
    assert row[0] == "full" and want is None or S.choose(*row) == want, (row, S.choose(*row))
folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "workflows")
for file in ("magi2_home_attention", "magi2_home_30_seconds"):                                                         # the page's file and the one for the API say the same
    saved = next(n for n in json.load(open(f"{folder}/{file}.json", encoding="utf-8"))["nodes"] if n["type"] == "MAGI2HomeAttention")["widgets_values"]
    sent = next(n for n in json.load(open(f"{folder}/api/{file}_api.json", encoding="utf-8")).values() if n["class_type"] == "MAGI2HomeAttention")["inputs"]
    assert dict(zip(names, saved, strict=True)) == {n: v for n, v in sent.items() if n != "model"}, (file, saved, sent)
assert "tau 0.9 in every step, 256 extra tokens" in chosen("sol") and "tau 0.9 in every step, all" in chosen("spark adaptive") and "tau 0.4 at pure noise to 0.9, all" in chosen("spark adaptive", tau_noise=.4)
assert "Lower first_step" in note("spark", first=17) and "last_step 3" in note("sol", last=3) and "plain" not in note("mamad") and "full attention is faster" in note("mamad") and "faster" not in note("spark")
assert S.engine_of(S.choose("mamad")) is mamad05 and S.engine_of(S.choose("mamad 0.6")) is mamad          # saved workflows stay at 0.5
from engine import mamad07
assert S.engine_of(S.choose("mamad 0.7")) is mamad07
was = S._without_kernels, S._card, mamad07.unusable                                                      # 0.7 where it cannot run: 0.6, and one line says why
there = os.path.exists
some, over = lambda *grid, more=0: (grid, (math.prod(grid) + more, 100, 28)), "this clip is longer or larger than 0.7 can take so far."
for lack, card, whole_pack, (grid, sizes), behind, want, why in ((None, 50, True, some(5, 45, 40), 0, "0.7", None), (None, 40, True, some(5, 45, 40), 0, "0.6", "kernels for this card later"), ("none", 0, True, some(5, 45, 40), 0, "0.6", "RTX 50"),
        (None, 50, False, some(5, 45, 40), 0, "0.6", "lacks mamad_score.cubin, mamad_near7.cubin"), (None, 50, True, some(1, 38, 50), 0, "0.6", "larger clip"),
        (None, 50, True, some(17, 45, 80), 0, "0.7", None), (None, 50, True, some(17, 80, 45), 0, "0.7", None), (None, 50, True, some(17, 45, 80, more=3600), 3600, "0.7", None),      # 5 s at 1280x720, upright, with a picture as reference
        (None, 50, True, some(18, 45, 80), 0, "0.5", over), (None, 50, True, some(20, 32, 56), 0, "0.5", over), (None, 50, True, some(95, 25, 34), 0, "0.5", over), (None, 50, True, some(95, 32, 45), 0, "0.5", over),     # the main workflow's 30 s, both sizes: 2.8.7 crashed there
        (None, 50, True, some(95, 17, 23), 0, "0.5", over), (None, 50, True, some(7, 68, 120), 0, "0.5", over), (None, 50, True, some(17, 45, 80, more=7200), 7200, "0.5", over),
        (None, 40, True, some(17, 45, 80), 0, "0.6", "kernels for this card later"), (None, 40, True, some(95, 32, 45), 0, "0.5", over)):
    S._without_kernels, S._card, mamad.card = (lambda device: lack), (lambda: card), (lambda: card)
    os.path.exists = lambda path: there(path) if whole_pack else not str(path).endswith(("mamad_score.cubin", "mamad_near7.cubin")) and there(path)
    q = clip("v", S.choose("mamad 0.7", first_step=1), sizes=sizes, grid=grid, behind=behind)
    keeps = want != "0.7" or not S.OUTER
    assert q.sparse.choice.full_layers == ((0, 1, 38, 39) if keeps else ()) and [q.sparse.whole(i) for i in (0, 5, 38)] == [keeps, False, keeps] and q.sparse.whole(39, True) and not q.sparse.whole(5, True)
    few = clip("v", S.choose("mamad 0.7", first_step=1, full_layers="5"), sizes=sizes, grid=grid, behind=behind)                 # what the user sets wins
    assert few.sparse.choice.full_layers == ((0, 1, 5, 38, 39) if keeps else (5,)) and ("Layers 0, 1, 38, 39 keep full" in few.attention_note) == keeps, few.attention_note
    assert q.sparse.choice.version == want and isinstance(q.attention_note, Changed) == bool(why) and (f"{want} instead of 0.7" in q.attention_note) == bool(why) and (not why or why in q.attention_note), (want, q.attention_note)
os.path.exists, mamad.card = there, lambda: 30
S._without_kernels, S._card, mamad07.unusable = lambda device: None, lambda: 50, lambda c: None          # no room for 0.7: 0.6 does this layer and all that follow
def fast(layer, x, clip):
    clip.sparse.kept[layer.i] = types.SimpleNamespace(level=clip.sparse.level)
    if layer.i == 5:
        raise torch.cuda.OutOfMemoryError("made up")
    went.append(("0.7", layer.i)); return x
went, before, q = [], (mamad07.attention, mamad.attention), clip("w", S.choose("mamad 0.7", first_step=1), sizes=(9000, 100, 28))
mamad07.attention, mamad.attention = fast, lambda layer, x, clip: went.append(("0.6", layer.i)) or x
q.sparse.begin(1.)
for i in (4, 5, 6):
    q.sparse(types.SimpleNamespace(i=i), None, q, None)
assert went == [("0.7", 4), ("0.6", 5), ("0.6", 6)] and q.sparse.kept[4].level is None and 5 not in q.sparse.kept, (went, q.sparse.kept)
assert len(q.sparse.notes) == 1 and "0.6 instead of 0.7 from step 1 on, because the card had no room" in q.sparse.notes[0] and not q.sparse.broken and not q.sparse.full, q.sparse.notes
mamad07.attention, mamad.attention = before
S._without_kernels, S._card, mamad07.unusable = was
for version, there in (("0.5", mamad05), ("0.6", mamad)):                                             # also in plain PyTorch
    went, before = [], there.attention
    there.attention = lambda layer, x, clip, run: went.append(run)
    plain_way(None, None, types.SimpleNamespace(sparse=types.SimpleNamespace(choice=S.Choice("mamad", version=version))))
    there.attention = before
    assert went == [mamad_any.run], version
m = clip("m", S.Choice("mamad", first=1)); room.add((2, 5)); heard.clear()
passes([m], levels[:3])
assert len(seen) == 3 * 36 - 1 and {a[0] for a in seen} == {"own"} and ("m", 2, 5, "full") in calls and len(heard) == 1 and "no room" in heard[0] and sum("no room" in t for t in told) == 1, (len(seen), heard, told)
assert len(m.sparse.notes) == 1 and isinstance(m.sparse.notes[0], Changed) and "1 times a layer" in m.sparse.notes[0] and "first in step 2" in m.sparse.notes[0], m.sparse.notes
bad["own"].add((4, 10)); seen.clear(); heard.clear(); passes([m], levels[3:6])
assert len(seen) == 8 and {a[0] for a in seen} == {"own"} and len(heard) == 1 and "step 4, layer 10" in heard[0] and "a kernel is missing" in heard[0], (seen, heard)
assert "28 more after an error" in " ".join(told) and "computed no layer" in told[-1], told
from engine.mamad_check import WrongResult, check
import engine.mamad_check as mc
room.clear(); bad["own"].clear()
mc.machine = S.machine = lambda: "a card, driver 1"
for value, good in ((.05, True), (.31, False), (float("nan"), False)):                         # a wrong result: full attention from there on, and the report says so
    m = clip("w", S.Choice("mamad", first=1)); seen.clear(); heard.clear()
    mc.error = lambda *a: value
    mamad05.attention = lambda layer, x, clip, real=way("own"): (check(layer, x, clip, None, None), real(layer, x, clip))[1]
    calls.clear(); passes([m], levels[:2])
    assert len(m.sparse.notes) == 1 and ("5.0% error" in m.sparse.notes[0]) == good and ("open an issue" in m.sparse.notes[0] and "a card, driver 1" in m.sparse.notes[0]) != good, m.sparse.notes
    assert len(seen) == (72 if good else 0) and len(calls) == (8 if good else 80), (value, len(seen), len(calls))
mamad.ready = lambda device: "no RTX 50"; assert "plain PyTorch" in note("mamad") and clip("n", S.Choice("mamad")).sparse.plain
m = clip("p", S.Choice("mamad")); seen.clear(); heard.clear(); passes([m], levels[:1])
assert len(seen) == 0 and not heard, (len(seen), heard)                                       # first_step 7
m = clip("p", S.Choice("mamad", first=1)); bad["plain"].add((2, 3)); passes([m], levels[:2])
assert len(seen) == 36 + 1 and {a[0] for a in seen} == {"plain"} and "step 2, layer 3" in heard[0] and "plain PyTorch" in " ".join(told), (len(seen), heard)
print("Mamad-Attn: our kernels, plain PyTorch on older cards, full attention without room and after an error")
q = clip("v", S.Choice("mamad", first=1, full_layers=(5,))); seen.clear(); heard.clear(); passes([q], levels[:1])
assert isinstance(q.attention_note, Changed) and "Layers 0, 1, 38, 39 keep full" in q.attention_note and not {a[2] for a in seen} & {0, 1, 5, 38, 39}, (q.attention_note, seen)
S.attention = lambda layer, x, clip: calls.append((clip.name, clip.sparse.step, layer.i, "cheap")) or x
twice = S.give(types.SimpleNamespace(name="w", V=2560, sizes=[2560, 100, 28], rope=torch.zeros(2688, 96), refs=(None, None), sparse=None), S.Choice("spark"), [v for v in levels[:-1] for _ in (0, 1)] + [0.])
assert passes([twice], levels[:-1]) == passes([clip("w", S.Choice("spark"))], levels[:-1]) and "to 16" in twice.attention_note, twice.attention_note     # cfg 2: two passes per step, still 16 steps
print("the attention node: steps, layers, several clips, given frames and samplers with more passes are right")

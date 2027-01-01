"""Attention over nearby seconds: which keys every query sees, and that the choice of blocks gives the same as a mask. Needs no card.
python tests/test_nearby.py"""
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import nearby as N

torch.set_num_threads(1)


class Exact:
    """attend_part with plain floats: [heads, tokens, 128] queries, [groups, blocks, 128, 128] keys and values."""
    @staticmethod
    def attend_part(q, sq, k, sk, v, sv, sinks, T, gate):
        rows, H, G = len(gate), len(q), len(k)
        k, v = (x.reshape(G, -1, 128)[:, :T].repeat_interleave(H // G, 0) for x in (k, v))
        assert k.shape[1] == T and sk.shape[1] == (T + 127) // 128 and q.shape[1] >= rows and q.is_contiguous()
        w = torch.softmax(q[:, :rows] @ k.transpose(1, 2), -1)
        return (w @ v).transpose(0, 1).reshape(rows, -1).bfloat16()


for t, one, refs, rest, each, together in ((30, 920, 0, 700, 4, 4), (12, 300, 500, 333, 2, 1), (9, 100, 0, 77, 1, 2), (95, 64, 128, 129, 5, 3)):
    V = t * one; S, T = V + refs, V + refs + rest; n = (T + 127) // 128
    some = N.ways(V, S, T, one, t, each, together)
    assert some[0][0] == 0 and some[-1][1:] == (T, None) and all(x[1] == y[0] for x, y in zip(some, some[1:])) and all(a % 128 == 0 for a, _, _ in some)
    for a, b, blocks in some[:-1]:
        seen = torch.ones(n, dtype=torch.bool)
        if blocks:
            first, end, others, last = blocks
            seen[:] = False
            seen[first:end] = seen[others:last] = True
            assert first <= end <= others == V // 128 and last == n
        f, g = a // one, (b - 1) // one
        need = range(max(0, f - each) * one // 128, (min(V, (g + 1 + each) * one) + 127) // 128)
        assert seen[list(need)].all() and seen[V // 128:].all(), (a, b, blocks)
        assert seen[:V // 128].sum() * 128 <= (together + 2 + 2 * each) * one + 256
    if T < 6000:
        torch.manual_seed(1)
        q, k, v, gate = torch.randn(2, n * 128, 128) * .3, torch.randn(1, n, 128, 128) * .3, torch.randn(1, n, 128, 128), torch.zeros(T, 2)
        got = N.attend(Exact, (q, torch.zeros(2, n * 128), k, torch.zeros(1, n), v, None), None, T, gate, some)
        mask = torch.zeros(T, n * 128, dtype=torch.bool)
        for a, b, blocks in some:
            for x, y in [(0, n)] if blocks is None else [blocks[:2], blocks[2:]]:
                mask[a:b, x * 128:y * 128] = True
        score = (q[:, :T] @ k.reshape(1, -1, 128).transpose(1, 2))[:, :, :T].masked_fill(~mask[:, :T], -torch.inf)
        want = (torch.softmax(score, -1) @ v.reshape(1, -1, 128)[:, :T]).transpose(0, 1).reshape(T, -1)
        assert torch.allclose(got.float(), want, atol=2e-2), (got.float() - want).abs().max()
        for piece in (128, 1280, 2048):                                              # the same clip in pieces
            some_ = [N.attend(Exact, (q[:, a:a + piece], torch.zeros(2, n * 128)[:, a:a + piece], k, torch.zeros(1, n), v, None), None, T, gate[a:a + piece], some, a) for a in range(0, T, piece)]
            assert torch.equal(torch.cat(some_), got), piece
clip = SimpleNamespace(grid=(10, 5, 8), V=400, S=400, T=500, near=None, close=False)
assert N.give(clip, N.Choice(4.), 12.5).near is None and N.give(clip, None, 12.5).near is None                    # short: sees everything anyway
clip = SimpleNamespace(grid=(95, 32, 45), V=136800, S=136800, T=138692, near=None, close=False)
N.give(clip, N.Choice(4.), 12.5)
for level, close in ((1., False), (.9211, False), (.875, True), (.5, True), (torch.tensor([.9, .5]), False)):
    N.begin(clip, level)
    assert clip.close == close
pairs = sum((b - a) * (T if x is None else (x[1] - x[0] + x[3] - x[2]) * 128) for T in (clip.T,) for a, b, x in clip.near) / clip.T ** 2
assert .25 < pairs < .4 and abs(pairs - N.share(N.Choice(4.), 138692, 136800, 95, 12.5)) < 1e-6, pairs

# auto: off up to 30 s, 4 s to each side beyond. 0 is off
assert N.choose(0) is None is N.choose(-1) and [N.reach(N.Choice(-1), s) for s in (5, 30.4, 31.36, 120)] == [0, 0, 4, 4] and N.reach(N.choose(6), 12) == 0 < N.reach(N.choose(5), 12) and N.reach(None, 60) == 0
assert N.share(None, 1000, 900, 9, 12.5) == N.share(N.Choice(-1), 138692, 136800, 95, 12.5) == 1 and N.room_gb(N.Choice(-1), 138692, 136800, 95, 12.5) == 0 < N.room_gb(N.Choice(-1), 274000, 270720, 188, 12.5) < 1
assert not N.works(None, .1) and not N.works(N.choose(4), .9) and N.works(N.choose(4), .875)
assert "4 s before" in N.line(clip, N.choose(4), 12.5) and "too short" in N.line(SimpleNamespace(grid=(10, 5, 8)), N.choose(4), 12.5) and N.line(SimpleNamespace(grid=(10, 5, 8)), N.Choice(-1), 12.5) is None

# where nearby seconds work, they take the place of the other method, in all layers
from engine import sparse as P
s = P.Sparse(P.Choice("mamad", version="0.6", first=1), [1., .9, .5, 0.], 7., torch.zeros(8, 96), 2)
s.mamad = lambda layer, x, clip, full: "mamad"
for near in (False, True):
    s.begin(.5, near)
    assert s.on() != near and s(SimpleNamespace(i=5), 0, clip, lambda *a: "full") == ("full" if near else "mamad")
s.begin(.5)
assert s.on()

# time and memory: only clips beyond 30 s change, and a longer clip gains more
from engine import estimate as E
pc = {"card": "RTX 5090", "card_free_gb": 31, "ram_free_gb": 90, "ssd_gb_s": 7}
att = dict(method="mamad", first_step=2)
gains = []
for w, h in ((720, 512), (1280, 720)):
    for seconds in (30, 45, 60, 90, 120):
        ask = lambda **more: E.estimate({"clip": dict(width=w, height=h, seconds=seconds, steps=8, bits="1.58*8", loras=1, attention=att, small=[(1, .5, True), (6, .75, True)], **more), "pc": pc})
        a, b = ask(), ask(nearby=4. if seconds > 30 else -1)                      # -1, automatic, is off for now
        if not b["fits"]:
            assert w == 1280 and seconds > 50 and b["largest"]["clip"]["seconds"] == E.LONG, (seconds, b["why"])          # 53 s would fit, but longer than this no clip is clean so far
            print(f"{w}x{h}, {seconds:3} s: {b['why']} At most {b['largest']['clip']['seconds']} s")
            continue
        print(f"{w}x{h}, {seconds:3} s: {a['total_s'] / 60:5.1f} min, nearby {b['total_s'] / 60:5.1f} min ({b['low_s'] / 60:.0f} to {b['high_s'] / 60:.0f}); card {b['plan']['card_gb']:.1f} GB, RAM {b['plan']['ram_gb']:.0f} GB, pieces {b['plan'].get('piece')}; {[(x['first'], x['last'], x['width'], x['attention']) for x in b['plan']['spans']]}")
        if seconds == 30:
            assert a == b
        else:
            assert b["plan"]["spans"][-1]["attention"] == "nearby seconds" and "only calculated" in b["note"] and not b["exact"]
            gains.append(a["total_s"] - b["total_s"])
print("gains, s:", [round(x) for x in gains])

# the node: 0 changes nothing, also beside 'full'
root = Path(__file__).resolve().parents[1]
manage = types.SimpleNamespace(get_torch_device=lambda: torch.device("cpu"))
sys.modules.update({"comfy": types.SimpleNamespace(model_management=manage), "comfy.model_management": manage})
pack = sys.modules["pack"] = types.ModuleType("pack"); pack.__path__ = [str(root)]
node = importlib.import_module("pack.attention_node").MAGI2HomeAttention()
usual = "full", 0., -1., 0., "auto", 0, 10000, "auto"
assert node.set({"options": {}}, *usual)[0]["options"] == {"attention": None}
assert node.set({"options": {}}, *usual, nearby_seconds=-1.)[0]["options"] == {"attention": None}
some = node.set({"options": {}}, *usual, nearby_seconds=4.)[0]["options"]
assert some["attention"] is None and some["nearby"].seconds == 4 and node.set({"options": some}, *usual)[0]["options"]["nearby"] is None
both = node.set({"options": {}}, "mamad", *usual[1:], nearby_seconds=3.)[0]["options"]
assert both["attention"].method == "mamad" and both["nearby"].seconds == 3
print(f"nearby attention sees what it should; 30 s at 720x512: {100 * pairs:.0f}% of the pairs")

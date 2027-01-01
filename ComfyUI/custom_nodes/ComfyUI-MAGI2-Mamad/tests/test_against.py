"""The negative prompt inside attention, without a card: the real Model.step on two small made-up layers, with the kernels' formulas in plain PyTorch. python tests/test_against.py"""
import os, sys
from types import SimpleNamespace as N
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import layout
layout.WIDTH = 512                                                 # a narrow model: seconds instead of minutes
from engine import against as A, model as M, selftest as T
from engine.references import Latents

torch.set_num_threads(2)
W, gen = M.WIDTH, torch.Generator().manual_seed(1)
rand = lambda *s: torch.randn(s, generator=gen)
rms = lambda x: x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)


# ---- the kernels, as formulas (selftest.py), without their INT8
def quant_in(x, norm=None, sizes=None):
    y, start = rms(x.float()), 0
    for kind, n in enumerate(sizes):
        y[start:start + n] *= norm[kind if len(norm) > 1 else 0]
        start += n
    return y, torch.ones(len(x))


def mm8(xq, sx, w, sw, out=None, dst=None, bm=None):
    y = (xq.float() @ (w.float() * sw[:, None]).T).bfloat16()
    return out.add_(y) if out is not None else dst.copy_(y) if dst is not None else y


def norm_rope(raw, offset, heads, w, rope, out, start):
    y = rms(raw[:, offset:offset + heads * 128].float().view(-1, heads, 128)) * w
    s, c = rope[start:start + len(raw), None, :48], rope[start:start + len(raw), None, 48:]
    a, b = y[..., :48], y[..., 48:96]
    out[:, start:start + len(raw)] = torch.cat((a * c - b * s, b * c + a * s, y[..., 96:]), 2).transpose(0, 1).to(out.dtype)


def gates(x, p, out):
    return out.copy_(rms(x.float()) @ p.T)


def lora_in(x, a, norm=None):
    return (x.float() if norm is None else rms(x.float()) * norm) @ a.float().T


kernels = N(quant_in=quant_in, mm8=mm8, norm_rope=norm_rope, gates=gates, quant_blocks=lambda x, G=1024: (x.float(), torch.ones(len(x))), lora_in=lora_in, lora_out=lambda h, b, out: out.add_((h @ b.float().T).to(out.dtype)),
            mix=lambda s, last=None, nxt=None, sizes=None, first=None: mix(s, last, nxt, first), route_all=lambda src, *a: (src.mean((0, 2)),) * 3)
A.k = M.k = kernels


def mix(s, last, nxt, first):
    if last:
        for out, post, res in filter(None, (first, last)):
            s[:, :W] += out * post[:, :1]
            s[:, W:2 * W] += out * res[:, :1]
    if nxt is None:
        return None
    x = s[:, :W] + .5 * s[:, W:2 * W] + (first[0] * first[1][:, :1] if first and not last else 0)
    return x * nxt[0], s[:, :4].tanh(), s[:, 4:20].tanh()


def parts(layer, x, clip):
    """Queries, keys, values and gates of all tokens."""
    r = A._Reader(layer, x, clip)
    q, key, v = [], [], []
    for kind, a, b in r.rows(0, len(x)):
        q.append(torch.cat([r.queries(kind, a, b, g) for g in range(8)]))
        some = r.keys(kind, a, b)
        key.append(some[0]), v.append(some[1])
    return r, *(torch.cat(y, 1) for y in (q, key, v))


def attention(layer, x, clip):
    r, q, key, v = parts(layer, x, clip)
    seen = A._Seen(q, layer.sinks)
    seen.add(key, v)
    y = seen.result().transpose(0, 1)
    for kind, a, b in list(r.rows(0, len(x))):
        x[a:b] = r.out(kind, a, b, y[a:b])
    return x


def add_head(weights, src, h, tok, w, counts, sizes):
    src[:, h] = torch.tanh(src[:, h] * weights)
    return torch.stack([y.float().square().view(len(y), 2, 256).sum((0, 1)) for y in src[:, h].split(sizes)])


M.attention = attention
M.feed_forward = lambda layer, x, sizes: (x.sin(), x.repeat(1, M.HEADS * 512 // W) if layer.moe else None)
M.experts = N(add_head=add_head)
M.LAYERS = 3


def layer(i, mods, lora=False):
    r, m = lambda *s: torch.rand(s, generator=gen) + .5, lambda rows, columns: T._Matrix(rows, columns, mods, gen)
    qkv, proj = m(10240, W), m(W, 8192)
    parts = {"attention.linear_qkv": qkv.add_lora(gen), "attention.linear_proj": proj.add_lora(gen)} if lora else {}
    return N(i=i, moe=i == 1, mixers=[(1.1, 0), (.9, 0)], router=None, bias=None, lora=parts, merge=lambda: proj(), norm=r(mods, W), q_norm=r(mods, 128), k_norm=r(mods, 128), sinks=rand(64),
             gate=[rand(64, W) / W ** .5 for _ in range(mods)], qkv=qkv, proj=proj)


layers = {0: layer(0, 3), 1: layer(1, 1, True), 2: layer(2, 1)}
embed, final = {n: (rand(4 * W, w) / 9, rand(4 * W) * .1) for n, w in (("video", 48), ("audio", 64), ("text", 5120))}, [rand(n, 4 * W) / 99 for n in (48, 64)]


def model():
    m = object.__new__(M.Model)
    m.device, m.text, m.energy, m.embed, m.final, m.layers, m.shuttle, m.look = torch.device("cpu"), {}, {}, dict(embed), final, layers, None, lambda i: None
    return m


class Plan:
    saw = lambda self, layer, energy: seen.append(energy)


class Loader:
    get, release = lambda self, at: dict(level=1, decode=lambda: .7), lambda self: None


seen, prompt, other = [], rand(37, 5120) / 9, rand(12, 5120) / 9
calls = []


def run(options, text=prompt, level=.9, clips=1, refs=None, sparse=None):
    seen.clear()
    m, every = model(), [text] + [prompt * 1.5] * (clips - 1)
    m.project(*every, *A.texts(options, every))
    row = [M.Clip(m, t, 128, 96, .6, 7, refs=refs) for t in every]
    lines = [A.give(m, c, options, c.words) for c in row]
    for c in row:
        c.sparse = sparse
    out = m.step(row, [(c.video, c.audio) for c in row], level, level, Plan(), Loader(), lambda: None)
    return out, lines, list(seen)


equal = lambda a, b: all(torch.equal(x, y) for one, two in zip(a, b) for x, y in zip(one, two))
off = lambda a, b: float((a - b).norm() / b.norm())
with torch.no_grad():
    plain, lines, energy = run({})
    assert lines == [None]
    choice = lambda strength=2.5, text=other: dict(against=(A.Choice(text, prompt, strength),))
    # off, or the prompt itself, or outside its noise levels: the same bits
    for name, options, level in (("strength 0", choice(0.), .9), ("the same text", choice(2.5, prompt.clone()), .9), ("another prompt's", dict(against=(A.Choice(other, other * 2, 2.5),)), .9)):
        out, lines, _ = run(options, level=level)
        assert equal(out, plain), name
        print(name + ": the same bits", lines)
    for level in (.5, .98):
        assert equal(run(choice(), level=level)[0], run({}, level=level)[0]), level
    sigma = lambda i, n: 7 * (1 - i / n) / (1 + 6 * (1 - i / n))      # who and what is there comes from the prompt alone: the first quarter of the steps
    clip = lambda after: type("Clip", (), dict(rope=torch.zeros(1), T=1))()
    acts = lambda after, n: [i + 1 for i in range(n) if A.Against(torch.zeros(3, 4), 1., clip(after), after).on(sigma(i, n))]
    assert [acts(after, n) for after in (None, A.AFTER) for n in (8, 16)] == [[3, 4, 5, 6], [*range(5, 13)]] * 2 and acts(0., 8) == [1, 2, 3, 4, 5, 6] and acts(.7, 8) == [] and acts(.5, 8) == [5, 6]
    # on: the clip changes, the plan of the experts counts the clip alone
    out, lines, e = run(choice())
    print(lines, f"video {off(out[0][0], plain[0][0]):.3f}, sound {off(out[0][1], plain[0][1]):.4f}")
    assert not equal(out, plain) and all(x.isfinite().all() for x in out[0]) and [x.shape for x in e] == [x.shape for x in energy]
    # beside another clip: each as alone
    two = run(choice(), clips=2)[0]
    assert off(two[0][0], out[0][0]) == 0 and equal(two[1:], run({}, clips=2)[0][1:])

    # with a reference picture and a reference sound
    refs = Latents(images=[rand(48, 1, 5, 7)], audios=[rand(9, 64)], audio_parents=[-1])
    with_refs, _, _ = run(choice(), refs=refs)
    without = run({}, refs=refs)[0]
    assert not equal(with_refs, without) and off(with_refs[0][0], without[0][0]) < .3 and with_refs[0][0].isfinite().all()

    # without the shortcut: the same text as negative goes through all layers and changes next to nothing; weaker is less
    A._same, was = lambda a, b: a.shape == b.shape and a is b, A._same
    twin, _, _ = run(dict(against=(A.Choice(prompt.clone(), prompt, 2.5),)))
    A._same = was
    print(f"the same text through all layers: video {off(twin[0][0], plain[0][0]):.2e}")
    assert off(twin[0][0], plain[0][0]) < .02 * off(out[0][0], plain[0][0])
    assert off(run(choice(.5))[0][0][0], plain[0][0]) < off(out[0][0], plain[0][0])

    # any attention: it is called as before, with the same input
    def cheap(layer, x, clip, full):
        calls.append(layer.i)
        return full(layer, x, clip)
    cheap.begin = lambda level, close=False: None
    assert equal(run(choice(), sparse=N(begin=lambda v, c=False: None, __call__=None) and type("S", (), {"begin": lambda s, v, c=False: None, "__call__": lambda s, *a: cheap(*a)})())[0], out) and calls == [0, 1, 2]

    # the estimate against two whole attentions
    m = model()
    m.project(prompt, other)
    clip = M.Clip(m, prompt, 128, 96, .6, 7)
    for i in range(3):
        x = m.embed_state(clip, clip.video, clip.audio, .9, .9)[:, :W].clone()
        r, q, key, v = parts(layers[i], x, clip)
        end = clip.T - clip.sizes[2]
        words, wrong = (key[:, end:], v[:, end:]), (rand(8, 12, 128) * key.std(), rand(8, 12, 128) * v.std())
        far = A._Blocks(end, x.device)
        far.add(0, key[:, :end])
        got, want = [], []
        for g in range(8):
            some, sinks = q[g * 8:g * 8 + 8, :clip.V], layers[i].sinks[g * 8:g * 8 + 8]
            got.append(A.difference(some, 0, key[g, :clip.V], far.done(), g, (words[0][g], words[1][g]), (wrong[0][g], wrong[1][g]), sinks))
            score = torch.cat((some @ key[g].T / 128 ** .5, sinks[:, None, None].expand(-1, clip.V, 1)), 2).softmax(2)
            share = score[:, :, end:-1].sum(2, keepdim=True)
            want.append(share * ((some @ words[0][g].T / 128 ** .5).softmax(2) @ words[1][g] - (some @ wrong[0][g].T / 128 ** .5).softmax(2) @ wrong[1][g]))
        got, want = torch.cat(got), torch.cat(want)
        print(f"layer {i}: difference by estimate against exact {off(got, want):.4f}")
        assert off(got, want) < .1
    # the limit
    x, push = rand(50, W), rand(50, W) * 1e4
    y = A.limited(x, push, 20.)
    assert float((y.abs().sum(1) / x.abs().sum(1)).max()) <= 1 + A.ALPHA * (A.TAU - 1) + 1e-4 and torch.equal(A.limited(x, x * 0, 2.5), x)
    # settings are compared by content, and travel in a CONDITIONING
    a, b = A.Choice(other, prompt), A.Choice(other.clone(), prompt.clone())
    assert a == b and a != A.Choice(other, prompt, 1.) and a != A.Choice(prompt, other)
    files = A.into(dict(options=dict(attention=None)), [[prompt[None], {A.KEY: (a,)}]])
    assert files["options"] == dict(attention=None, against=(b,)) and A.into(files, [dict(cross_attn=prompt)]) is files
    assert "pieces" in A.give(m, clip, files["options"], prompt, True) and A.room_gb({}, 60000) == 0 < A.room_gb(files["options"], 60000)
print("against: ok")

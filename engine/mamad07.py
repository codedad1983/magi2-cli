"""Mamad-Attn 0.7 (experimental, RTX 50): the same attention as mamad.py, chosen in one pass.

The mean of every 16 like queries meets every single key (kernel "score"), and a block of 128 queries takes the keys whose log2 of weight x size of the value x gate lies above ONE threshold for all heads in one of its 8 means.
That threshold comes from a count of the scores in this very step, so that the blocks take the share PAIRS of all keys. No table learned beforehand, no lists of groups, no waiting for the card in between."""
import math
import os
import traceback
from types import SimpleNamespace

import torch

from . import cu, kernels as k, mamad as m
from .mamad import Lists, Tables, _directions, _go, _struct, _swap, _up
from .mamad_check import exact_rows, judge, rows_of

m.FILES[50].update(score="mamad_score.cubin", near7="mamad_near7.cubin")
PAIRS = .16                                                          # the share of the picture keys that a block of 128 queries takes, over all heads
FIRST = 2.                                                           # the first latent frame: its blocks are sorted apart, and their threshold is so many powers of two lower. None: all its pairs, as in 0.6
BINS, SLOT, CK, TOGETHER = 1024, 2 * (16384 + 512), 512, 8           # CK: entries of a chunk of the lists, as in the kernels
CUTS = 4                                                             # rounds for each cut of the sorting: 8 cost 0.8 ms more and choose no better
SHARE = {0: .15, 1: .15, 38: .25, 39: .25}                            # the layers with a matrix each for picture, sound and text; PAIRS for all others
CELLS = 0                                                            # so many rounds of the sorting are left out from the second step on: their cells come from the step before
_plans = {}


def _plan(V, first, device):
    """As mamad._halves(), with the first tokens apart from the start, and parts that are small enough stay as they are."""
    if (V, first, device) not in _plans:
        up, cut, rounds = lambda x: torch.tensor(x, dtype=torch.int32, device=device), sorted({0, first, V}), []
        while max(b - a for a, b in zip(cut, cut[1:])) > 1024:
            mid = [a + (b - a + 128) // 256 * 128 if b - a > 1024 else b for a, b in zip(cut, cut[1:])]
            rounds.append((len(mid), up(cut), up(mid)))
            cut = sorted({*cut, *mid})
        if len(_plans) > 7:
            _plans.clear()
        _plans[V, first, device] = rounds, len(cut) - 1, up(cut)
    return _plans[V, first, device]


def _sort(y, V, first, old=None):
    """mamad._cut() for the queries and the keys together: as many launches as for one of them. y [H, V, 16]. old: the order of the step before; its large cells stay, and only the last rounds and the tree are made anew."""
    d, H, go, i32 = y.device, len(y), lambda *a: _go("sort", *a), torch.int32
    order, chunks = torch.arange(V, dtype=i32, device=d).expand(H, -1).contiguous() if old is None else old.clone(), V // 128
    rounds, last, c_last = _plan(V, first, d)
    for parts, c, m in rounds[0 if old is None else CELLS:]:
        way, hist, lim = torch.empty((H, parts, 17), device=d), torch.zeros((H, parts, 1024), dtype=i32, device=d), torch.empty((H, parts, 2), dtype=i32, device=d)
        pos, count, new, total = torch.empty((H, V), dtype=torch.uint16, device=d), torch.empty((H, chunks, 2), dtype=i32, device=d), torch.empty((H, V), dtype=i32, device=d), torch.zeros((H, chunks + 1, 2), dtype=i32, device=d)
        go("dirs", H * parts, 256, 83968, y, order, c, way, V, parts, CUTS)
        go("spread", H * _up(V, 4096), 256, 4096, y, order, c, way, pos, hist, V, parts)
        go("border", H * parts, 256, 4096, hist, c, m, lim, parts)
        go("sides", _up(H * chunks, 8), 256, 0, pos, c, lim, count, V, parts, H)
        total[:, 1:] = count.cumsum(1, dtype=i32)
        go("move", _up(H * chunks, 8), 256, 0, pos, order, c, m, lim, total, new, V, parts, H)
        order = new
    if old is not None and CELLS > 50:
        return order
    go("tree2", H * last, 256, 42240, y, c_last.expand(H, -1).contiguous(), order, V, last, CUTS)
    return order


def _orders(q, key, V, Tn, kept, first):
    """What queries and keys are sorted by, and their orders. first: so many tokens, the first frame, stay apart."""
    n, nb, d = Tn // 128, V // 128, q.device
    y = torch.empty((72, V, 16), dtype=torch.float16, device=d)
    _go("sort", "project", 64 * nb, 256, 16384, q, kept.R, y, n, nb)
    x = _swap(key.view(8, Tn, 128)[:, :V]).float() @ kept.look
    z = x - x.mean(1, keepdim=True)
    y[64:] = z / z.abs().amax((1, 2), keepdim=True)
    old = getattr(kept, "order", None) if CELLS else None
    order = _sort(y, V, first, None if old is None or old.shape[1] != V or kept.cells != first else old)
    if CELLS:
        kept.order, kept.cells = order, first
    return order[:64], order[64:].contiguous(), x


def _tables(packed, sinks, T, V, order, x, size):
    """mamad._tables(), with the sizes of the values made in the order of the keys at once. order, x: from _orders(). size [8, 128, 256]: value_matrix()."""
    q, sq, key, sk, v, sv = packed
    packed.clear()
    d, Tn, n, nb, g0 = q.device, q.shape[1], _up(T, 128), V // 128, V // 32
    G = _up(g0, 128) * 128
    var = x.gather(1, order.long()[:, :, None].expand(-1, -1, 16)).view(8, g0, 32, 16).var(2, unbiased=False).sum(2) * sk.view(8, 1).square()
    bias = torch.full((8, G), -1e9, device=d)
    bias[:, :g0] = 5 + .5 * var.clamp_max(4) * math.log2(math.e)
    m8, sv = T // 8 * 8, sv.view(8, 128)
    mu = (_swap(v.view(8, Tn, 128)[:, :m8].reshape(8, -1, 8, 128).sum(1, dtype=torch.int32)).sum(1) * sv / m8).contiguous()
    vs = ((127 * sv + mu.abs()) / 4).contiguous()                    # values are 8-bit floats up to 4, with their mean taken off
    K, V8 = torch.empty((8, Tn, 128), dtype=torch.int8, device=d), torch.empty((8, Tn, 128), dtype=torch.uint8, device=d)
    Kb, Vb = torch.zeros((8, G, 128), dtype=torch.int8, device=d), torch.zeros((8, G, 128), dtype=torch.uint8, device=d)
    _go("table", "arrange", 8 * Tn // 128, 256, 8192, key, v, order, sv.contiguous(), mu, vs, K, V8, Kb, Vb, T, Tn, V, G)
    f = (size.float() * sv[:, :, None]).transpose(1, 2)              # [8, 256, 128]
    sf = f.abs().amax((1, 2)).clamp_min(1e-30) / 127
    f8, S = _swap((f / sf.view(8, 1, 1)).round().to(torch.int8)).contiguous(), torch.empty((64, V), device=d)
    _go("score", "lengths", 8 * nb, 256, 32768, v, order, f8, sf.log2().contiguous(), S, Tn, V)
    t = _struct(Tables, K=K, V=V8, Kb=Kb, Vb=Vb, Sk=sk.contiguous(), Skb=sk.contiguous(), Bias=bias, Size=S, SizeG=S, Sink=sinks.float().contiguous(), T=T, Tn=Tn, Vn=V, G=G, n=n, nb=nb)
    return dict(t=t, q=q, sq=sq, vs=vs, mu=mu)


def _leaves(tab, gate, order, first):
    """The order of all queries [64, n * 128], then the means of 16 neighbours in it: INT8, scales and the mean of their squared gates."""
    t, q, d = tab["t"], tab["q"], tab["q"].device
    n, V, na = t.n, t.nb * 128, t.nb * 8
    rest = torch.arange(V, n * 128, dtype=torch.int32, device=d)
    rest[t.T - V:] = -1
    order, rows = torch.cat([order, rest.expand(64, -1)], 1).contiguous(), _up(na, 128) * 128
    a, sa, g = torch.empty((64, rows, 128), dtype=torch.int8, device=d), torch.empty((64, rows), device=d), torch.empty((64, na), device=d)
    _go("sort", "leaves", 64 * rows // 128, 256, 0, q, tab["sq"], order, a, sa, gate, g, n, na, rows, 64)
    if first:
        g[:, :first // 16] *= 4. ** FIRST
    return order, a, sa, g


def _threshold(t, a, sa, g, pairs):
    """[64] the same number: from which log2 of weight x value x gate on a key is taken, so that this share of all is."""
    hist = torch.zeros(BINS, dtype=torch.int32, device=a.device)
    _go("score", "count", 64 * _up(a.shape[1] // 128, 4), 256, SLOT + 4 * BINS, t, a, sa, g, hist, t.nb * 8, a.shape[1])
    c = hist.flip(0).cumsum(0, dtype=torch.int64).float()
    j = (c < pairs * c[-1]).sum()
    return ((BINS - j).float() / 8 - 96).expand(64).contiguous()


def run(packed, sinks, T, V, gate, size, kept, level, first=0, exact=True, pairs=None):
    """As mamad.run(), but packed has no sizes of the values, and size is value_matrix() instead of the learned shares."""
    d, packed, i32 = gate.device, list(packed), dict(dtype=torch.int32, device=gate.device)
    if getattr(kept, "level", None) != level:
        kept.level = None
        _directions(kept, packed, V, level)
        kept.level = level
    ahead = 0 if FIRST is None or first >= V else first
    order, of_k, x = _orders(packed[0], packed[2], V, packed[0].shape[1], kept, ahead)
    tab = _tables(packed, sinks, T, V, of_k, x, size)
    t = tab["t"]
    order, a, sa, g = _leaves(tab, gate, order, ahead)
    thr = _threshold(t, a, sa, g, pairs or PAIRS)
    N, wide, at_once = 8 * t.nb, V // CK + 4, TOGETHER if V < 45000 else 2               # at_once: key heads in one launch; more need more memory for their lists
    taken, rest = torch.empty((64 * t.nb, t.G), **i32), torch.empty((64 * t.nb, t.G, 4), dtype=torch.float16, device=d)
    _go("score", "score", 64 * a.shape[1] // 128, 256, SLOT, t, a, sa, g, thr, taken, rest, t.nb * 8, a.shape[1])
    del x, a, sa, g
    out, todo = torch.empty((T, 8192), dtype=torch.bfloat16, device=d), list(range(0, 8, at_once))
    while todo:
        kept.keys = getattr(kept, "keys", .25 * V)
        room, seen = int(at_once * N * (kept.keys / CK + 1)), []
        l = dict(Next=torch.zeros((8, 2), **i32), KChunk=torch.empty((8 * N, wide), **i32), KList=torch.empty((room, CK), **i32), KCount=torch.zeros((64, t.nb), **i32), GChunk=0, GList=0, GCount=0, RU=0, RM=0, RN=0, wide=wide, gwide=0, room=room, groom=0)
        ls = _struct(Lists, **l, GRest=rest)
        for kv in todo:
            _go("score", "pack7", at_once * N, 128, 0, taken, l["Next"][kv], l["KChunk"], l["KList"], l["KCount"], t.G, V // 32, wide, room, kv * N)
            _go("near7", "near7", at_once * N, 128, 3 * 16384 + 1024, t, ls, tab["q"], tab["sq"], order, gate, tab["vs"], tab["mu"], out, kv)
        share = l["KCount"].float().mean(1) / V
        seen = l["Next"][:, 0].tolist()
        todo = [kv for kv in todo if seen[kv] > room]                                     # their lists were too small: once more with larger ones
        if todo:
            kept.keys = 1.2 * max(seen) * CK / (at_once * N)
        del l, ls
    if exact:
        m._exact(tab, order, gate, out, first if FIRST is None else 0)
    return out, share


# ---- in the clip

def pick(w, kind):
    return w[kind if len(w) > 1 else 0]


RAN = 61200, 17, 3600, 3900                                      # picture tokens, latent frames, tokens per frame, other tokens (sound, text, references): the most that 0.6 and 0.7 have run. 0.7 crashed in a clip of 30 s


def beyond(clip):
    """Whether this clip is larger than all that 0.6 and 0.7 have run. Then 0.5 computes it."""
    frames, high, wide = clip.grid
    return any(n > most for n, most in zip((clip.V, frames, high * wide, sum(clip.sizes) - clip.V), RAN))


def unusable(clip):
    """Why these kernels do not serve this clip, or None. Then mamad.py does it. The rest of a sentence that begins with "0.7, which"."""
    if m.card() != 50:
        return "will get its kernels for this card later."
    lacking = [file for file in map(m.FILES[50].get, m.NEWER) if not os.path.exists(os.path.join(m.HERE, file))]
    if lacking:
        return f"is not complete: engine/ lacks {', '.join(lacking)}. Install this pack again."


def _kinds(layer, sizes, T):
    """[(kind, its tokens)]: all at once, or picture, sound and text one by one for a layer with a matrix, a norm or a gate for each."""
    if layer.qkv.mods == layer.proj.mods == len(layer.gate) == len(layer.q_norm) == 1:
        return [(0, slice(0, T))]
    at = [0, sizes[0], sizes[0] + sizes[1], T]
    return [(kind, slice(at[kind], at[kind + 1])) for kind in range(3) if at[kind + 1] > at[kind]]


def _matrix(matrices, kind):
    return matrices(kind) if matrices.mods > 1 else matrices()


def _inputs(layer, x, clip, kinds):
    """Queries in INT8 with their scales, and keys and values [8, T, 128] in BF16."""
    T, sizes = len(x), clip.sizes
    lora = (getattr(layer, "lora", None) or {}).get("attention.linear_qkv")
    down = lora.down(x, sizes, layer.norm) if lora else None
    xq, sx = k.quant_in(x, layer.norm, sizes)
    q = sq = None
    key, v = x.new_empty((8, T, 128)), x.new_empty((8, T, 128))
    for kind, sl in kinds:
        (w, sw), a, sa = _matrix(layer.qkv, kind), xq[sl], sx[sl]
        more = (down[sl], lora.part(kind)[1]) if lora else None
        some, scales = k.queries8(a, sa, w, sw, pick(layer.q_norm, kind).contiguous(), clip.rope[sl], more)
        if len(kinds) == 1:
            q, sq = some, scales
        else:
            if q is None:
                q, sq = some.new_zeros((64, _up(T, 128) * 128, 128)), scales.new_ones((64, _up(T, 128) * 128))
            n = sl.stop - sl.start
            q[:, sl], sq[:, sl] = some[:, :n], scales[:, :n]
        raw = k.mm8(a, sa, w[8192:9216], sw[8192:9216])
        k.norm_rope(k.lora_out(more[0], more[1][8192:9216], raw) if lora else raw, 0, 8, pick(layer.k_norm, kind).contiguous(), clip.rope, key, sl.start)
        v[:, sl] = k.values16(a, sa, w, sw, more).view(-1, 8, 128).transpose(0, 1)
    return q, sq, key, v


def branch(layer, x, clip, gate, kinds):
    """mamad.branch() for these kernels."""
    s, sizes, T = clip.sparse, clip.sizes, len(x)
    V = clip.V // 128 * 128
    q, sq, key, v = _inputs(layer, x, clip, kinds)
    kept = cu.moved(s.kept.get(layer.i, SimpleNamespace()), x.device)
    try:
        if not hasattr(kept, "size"):
            kept.size = m.value_matrix(*layer.proj())
        want = None
        if s.error is None:                                              # once per clip, in the first layer that comes here: right on this card?
            try:
                some = rows_of(clip.V, x.device)
                want = exact_rows(q, sq, key, v, layer.sinks, gate, some)
            except torch.cuda.OutOfMemoryError as e:
                traceback.clear_frames(e.__traceback__)
                s.error = -1.
                s.say("Mamad-Attn was not checked on this card: no room for it.")
        first, (key, sk) = m.first_frame(clip), m.pack_keys(key, max(layer.k_norm, key=lambda w: float(w.float().square().mean())))
        alone = first if FIRST is None else 0                            # so many picture tokens get all their pairs, beside sound, text and references
        rows = m.exact_rows(q, sq, key, sk, v, layer.sinks, gate, T, V, alone)            # not on a second stream: with cudaMallocAsync its results could be freed there while this one still read them
        packed = [q, sq, key, sk, *m.pack_values(v)]
        del q, sq, key, sk, v
        out, share = run(packed, layer.sinks, T, V, gate, kept.size, kept, s.level, first, False, SHARE.get(layer.i))
        for a, part in rows:
            out[a:a + len(part)] = part
        if want is not None:
            judge(layer, clip, want, out[some])
        s.shares.append(m.pairs(share, V, T, alone))
        return out
    finally:
        s.kept[layer.i] = cu.moved(kept, "cpu")


def __getattr__(name):
    """Everything that is the same as in 0.6 (packing, checks, the card). Not run_ranges(): clips in pieces get 0.6."""
    if name == "run_ranges" or name.startswith("__"):
        raise AttributeError(name)
    return getattr(m, name)


def attention(layer, x, clip, run=None):
    """mamad.attention() for version 0.7. run: plain PyTorch (mamad_any.py), which stays 0.6."""
    if run is not None or clip.V < m.LEAST or unusable(clip):
        return m.attention(layer, x, clip, **({"run": run} if run else {}))
    gate, kinds = torch.empty((len(x), 64), device=x.device), _kinds(layer, clip.sizes, len(x))
    for kind, sl in kinds:
        k.gates(x[sl], pick(layer.gate, kind), gate[sl])
    out = branch(layer, x, clip, gate, kinds)
    if len(kinds) == 1:
        return m.output(layer, out, x, clip.sizes)
    lora = (getattr(layer, "lora", None) or {}).get("attention.linear_proj")         # mamad.output() with a matrix for each kind
    more = lora.down(out, clip.sizes) if lora else None
    xq, sx = k.quant_blocks(out)
    for kind, sl in kinds:
        k.mm8(xq[sl], sx[sl], *_matrix(layer.proj, kind), dst=x[sl], bm=256)
    return lora.up(more, x, clip.sizes) if lora else x

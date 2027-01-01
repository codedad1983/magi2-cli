"""Mamad-Attn 0.6 (experimental): attention that computes only the important pairs of video tokens exactly.

Queries are sorted into blocks of 128 like ones, in four parts of 32. Keys are sorted into groups of 32 like ones. A block looks at the mean key of every group,
reads the groups that matter, and each part takes the single keys that matter to it. Every other key still counts, through the mean of its group.
Sound, text and all references are exact: as keys for every token, and as queries for all keys. So are the queries of the first latent frame. How many groups and keys a head gets was learned beforehand
(mamad_shares.safetensors: for each noise level, layer and head). This changes the clip a little.

With its own kernels for RTX 50, 40 and 30 cards; older ones use mamad_any.py. attention() writes into x only at the end, so that after an error x is still the input."""
import ctypes
import math
import os
import traceback
from types import SimpleNamespace

import torch

from . import cu, kernels as k
from .files import SafeFile
from .mamad_check import check

HERE = os.path.dirname(os.path.abspath(__file__))
LEAST, SMALLEST = 2048, 128                                          # video tokens: these kernels need so many, mamad_any.py so many
PIECE = 32768                                                        # tokens at a time while queries are made with a LoRA
CLIP = 4.5                                                           # the largest key in INT8, in units of the keys' rms: all keys of a head share one scale
ROWS = 8192                                                          # exact queries at a time in exact_rows()
TAIL = 2048                                                          # exact queries (sound, text, references) at a time: 0.14 GB
CUTS = 8                                                             # rounds for each cut of the sorting
LOG = math.log2(math.e) / 128 ** .5
FILES = {card: {name: file.format(name) for name in ("sort", "table", "pick", "near")} for card, file in ((50, "mamad_{}.cubin"), (40, "mamad_{}.sm89.cubin"), (30, "mamad.sm86.cubin"))}
FILES[30]["sort"] = FILES[40]["sort"] = "mamad_sort.sm86.cubin"                       # the same code
FILES[50]["units"] = "mamad_units.cubin"
NEWER = ("score", "near7")                                           # files that only mamad07.py needs and asks for
UNITS = 12                                                           # RTX 50: tiles with many blocks are cut into units of so many, so that no part of the card waits for the longest tile
SETTLED, SAMPLE = .96, 4096                                          # see _directions(); keys looked at for the thresholds
SHARES, LONG = "mamad_shares.safetensors", "mamad_shares_long.safetensors"
LONG_FROM = 190000                                                   # picture tokens: LONG was tested at 193,800 (30 s at 960x544) and 342,000 (1280x720). With fewer tokens the same share of the keys gives a larger error
TEST = [z for z in os.environ.get("MAMAD_TEST", "").split(":", 1) if z]             # only for tests: "40:/folder" runs the kernels for RTX 40 (or 30) on an RTX 50, from the PTX files in that folder
P, I = ctypes.c_void_p, ctypes.c_int
_modules, _shares, _turn, _pieces, _plans, _fn_cache = {}, {}, {}, {}, {}, {}


def _flag(name, default=True):
    """Runtime env toggle (0/false/off/no -> False, 1/true/on/yes -> True)."""
    v = os.environ.get(name)
    return default if v is None or v == "" else v.strip().lower() not in ("0", "false", "off", "no")


def has_fn(file_key, name):
    """Whether the compiled cubin/ptx for this card exports `name` in module `file_key`."""
    try:
        c = card()
    except Exception:
        return False
    key = (c, file_key, name)
    if key not in _fn_cache:
        file = cu.file_for(FILES[c][file_key])
        try:
            if file not in _modules:
                with open(os.path.join(TEST[1], file.replace(".cubin", ".ptx")) if TEST else os.path.join(HERE, file), "rb") as f:
                    _modules[file] = cu.Module(f.read() + b"\0" * bool(TEST))
            _modules[file].fn(name)
            _fn_cache[key] = True
        except Exception:
            _fn_cache[key] = False
    return _fn_cache[key]


def has_near4_kv():
    """Whether the compiled near kernel for this card exports near4_kv (compact per-KV-group output)."""
    return has_fn("near", "near4_kv")


def card():
    """Which set of kernels: RTX 50, 40 or 30. RTX 40, H100 and H200 go without TMA: their threads copy the keys. RTX 30 and the A100 have no 8-bit floats either: they take the values in INT8."""
    if TEST:
        return int(TEST[0])
    chip = tuple(torch.cuda.get_device_capability())
    return 50 if chip[0] >= 10 else 40 if chip in ((8, 9), (9, 0)) else 30


def ready(device="cuda"):
    """Why it cannot run here, or None."""
    if not cu.made_for(device):
        return f"Mamad-Attn is made for {cu.CARDS}, and this is {torch.cuda.get_device_name(device)}. Choose spark or sol."
    lacking = [name for name in (*dict.fromkeys(cu.file_for(file) for name, file in FILES[card()].items() if name not in NEWER), SHARES, LONG) if not os.path.exists(os.path.join(HERE, name))]
    return f"engine/ lacks {', '.join(lacking)}. Install this pack again." if lacking else None


def extra_gb(tokens, tail=0):
    """Card memory beyond full attention, in GB. tail: how many of these tokens are exact: sound, text and references."""
    return .1 + 2.3e-5 * tokens                                      # measured: 0.14 at 15,900 tokens, 1.37 at 61,700, where two thirds of the keys were taken


# ---- launching

def _kind(name, pointers, numbers):
    return type(name, (ctypes.Structure,), {"_fields_": [(n, P) for n in pointers.split()] + [(n, I) for n in numbers.split()]})


Tables = _kind("Tables", "K V Kb Vb Sk Skb Bias Size SizeG Sink", "T Tn Vn G n nb")
Lists = _kind("Lists", "Next KChunk KList KCount GChunk GList GCount GRest RU RM RN", "wide gwide room groom")
Marks = _kind("Marks", "Loose Look Any BU BM BN Work Order Count Taken", "ng tiles")
Long = _kind("Long", "M L O Count", "groups ranges per")


def _struct(kind, **v):
    s = kind()
    s.keep = v
    for n, _ in kind._fields_:
        setattr(s, n, v[n].data_ptr() if torch.is_tensor(v[n]) else v[n])
    return s


def _go(file, name, grid, threads, memory, *args):
    file = cu.file_for(FILES[card()][file])
    if file not in _modules:
        with open(os.path.join(TEST[1], file.replace(".cubin", ".ptx")) if TEST else os.path.join(HERE, file), "rb") as f:
            _modules[file] = cu.Module(f.read() + b"\0" * bool(TEST))
    m = _modules[file]
    m.smem(name, memory)
    vals = [a if isinstance(a, (ctypes.Structure, ctypes.Array, P)) else P(a.data_ptr()) if torch.is_tensor(a) else I(a) for a in args]
    ptrs = (P * len(vals))(*[ctypes.addressof(v) for v in vals])
    cu._ck(cu._d().cuLaunchKernel(m.fn(name), grid, 1, 1, threads, 1, 1, memory, P(torch.cuda.current_stream().cuda_stream), ptrs, None), name)


def _up(a, b):
    return -(-a // b)


def _spread(n, m, device):
    """m places spread evenly over n."""
    return (torch.arange(m, device=device) * n + n // 2) // m


def _swap(x):
    """Rows [.., m * 128, 128]: the 16-byte pieces of row j in the order c ^ (j & 7), or back."""
    d = x.device
    if d not in _pieces:
        _pieces[d] = ((torch.arange(8, device=d)[None] ^ torch.arange(8, device=d)[:, None])[:, :, None] * 16 + torch.arange(16, device=d)).view(8, 128)
    return x.gather(-1, _pieces[d].repeat(x.shape[-2] // 8, 1).expand(x.shape))


# ---- the inputs in 8 bits

def _against_outliers(device):
    """The orthogonal 128 x 128 matrix that k.quantise() and k.queries8() turn queries with."""
    if device not in _turn:
        y = torch.eye(128, device=device)
        for a, b, c in ((1, 4, 32), (4, 4, 8), (16, 4, 2)):
            y = y.reshape(128 * a, b, c)
            y = y.sum(1, keepdim=True) - 2 * y.flip(1)
        y = y.reshape(128 * 64, 2)
        _turn[device] = torch.stack((y[:, 0] + y[:, 1], y[:, 0] - y[:, 1]), 1).view(128, 128) * 128 ** -.5
    return _turn[device]


def quant_kv_strided(out_kv, x8, s8, kv):
    """Bit-exact 1-pass H256 + row amax + INT8 quant directly from [V, 1024] BF16 into x8[V, 8192] & s8[V, 8] for KV group `kv`."""
    V = out_kv.shape[0]
    if V == 0:
        return
    _go("near", "quant_kv_strided", V, 128, 0, out_kv.contiguous(), x8, s8, V, kv)


def lora_down_kv_add(out_kv, a_weight, low, kv):
    """Direct BF16 Tensor Core MMA LoRA down-projection for KV group `kv`: low[:V] (+)= out_kv @ a_weight[:, kv*1024:(kv+1)*1024].T in FP32."""
    V, R = out_kv.shape[0], a_weight.shape[0]
    if V == 0 or R == 0:
        return
    _go("near", "lora_down_kv_add", _up(V, 64) * (R // 32), 128, 0, out_kv.contiguous(), a_weight.contiguous(), low, V, R, kv, 1 if kv > 0 else 0)


def pack_keys(key, k_norm):
    """[8, T, 128] BF16, after norm and rotation -> INT8 [8, n, 128, 128] and one scale for each head."""
    (H, T, D), n = key.shape, _up(key.shape[1], 128)
    scale = k_norm.float().square().mean().sqrt() * (CLIP / 127)
    if key.is_cuda and D == 128 and key.dtype == torch.bfloat16 and _flag("MAGI2_MAMAD_FAST", True) and _flag("MAGI2_PACK_KEYS_H128", True) and has_fn("near", "pack_keys_swapped"):
        Tn = n * 128
        out = torch.empty((H, Tn, D), dtype=torch.int8, device=key.device)
        _go("near", "pack_keys_swapped", H * (Tn // 4), 128, 0, key.contiguous(), scale.contiguous(), out, T, Tn)
        return out.view(H, n, 128, D), scale.expand(H).contiguous()
    out, turn = torch.zeros((H, n * 128, D), dtype=torch.int8, device=key.device), _against_outliers(key.device)
    for h in range(H):
        out[h, :T] = (key[h].float() @ turn / scale).round_().clamp_(-127, 127).to(torch.int8)
    return _swap(out).view(H, n, 128, D).contiguous(), scale.expand(H).contiguous()


def pack_values(v):
    """[8, T, 128] BF16 -> INT8 [8, n, 128, 128] in rows like the keys, and one scale for each head and feature."""
    (H, T, D), n = v.shape, _up(v.shape[1], 128)
    if v.is_cuda and D == 128 and v.dtype == torch.bfloat16 and _flag("MAGI2_MAMAD_FAST", True) and has_fn("near", "pack_values_amax") and has_fn("near", "pack_values_swapped"):
        Tn = n * 128
        v_c = v.contiguous()
        scale = torch.full((H, D), 1e-30, dtype=torch.float32, device=v.device)
        if T > 0:
            _go("near", "pack_values_amax", H * 64, 128, 0, v_c, scale, T)
        scale.div_(127)
        out = torch.empty((H, Tn, D), dtype=torch.int8, device=v.device)
        _go("near", "pack_values_swapped", H * (Tn // 32), 128, 0, v_c, scale, out, T, Tn)
        return out.view(H, n, 128, D), scale
    scale = v.abs().amax(1).float().clamp_(min=1e-30).div_(127)
    out = torch.zeros((H, n * 128, D), dtype=torch.int8, device=v.device)
    for h in range(H):
        out[h, :T] = (v[h].float() / scale[h]).round_().to(torch.int8)
    return _swap(out).view(H, n, 128, D).contiguous(), scale


def value_matrix(w, sw):
    """For each head of the output matrix the 32 numbers whose length is that of value x matrix. w [6144, 8192] INT8, turned like all matrices of this pack. -> [8, 128, 256] BF16"""
    d = w.device
    r = 1 - 2 * torch.eye(4, device=d).flip(1)
    r = torch.kron(torch.kron(torch.kron(r, r), r), r) / 16
    gram = torch.zeros((64, 128, 128), device=d)
    for a in range(0, len(w), 1024):
        y = ((w[a:a + 1024].float() * sw[a:a + 1024].view(-1, 1)).view(-1, 256) @ r.T).view(-1, 64, 128).transpose(0, 1)
        gram += y.transpose(1, 2) @ y
    e, u = torch.linalg.eigh(gram)
    return (u[..., -32:] * e[:, None, -32:].clamp_min(0).sqrt()).view(8, 8, 128, 32).transpose(1, 2).reshape(8, 128, 256).bfloat16()


def value_sizes(v, size, V, n):
    """log2 of the length of value x output matrix [64, n * 128]. The exact tokens count as endless, so that they are always read."""
    T, Tn = v.shape[1], n * 128
    s = torch.empty((64, Tn), device=v.device)
    if V < T:
        s[:, V:T] = 1e30
    if T < Tn:
        s[:, T:] = -1e30
    for a in range(0, V, PIECE):
        b = min(V, a + PIECE)
        yf = torch.bmm(v[:, a:b], size).float().view(8, -1, 8, 32)
        s[:, a:a + yf.shape[1]] = yf.square().sum(-1).clamp_min_(1e-30).log2_().mul_(.5).transpose(1, 2).reshape(64, -1)
    return s


# ---- sorting

def _follow(C, u, rounds=2):
    """The 16 directions in which C [H, 128, 128] is largest [H, 128, 16]. u: those of the step before, which these begin from: only products, nothing waits for the card. None: all from scratch."""
    if u is None:
        return torch.linalg.eigh(C)[1].flip(2)[:, :, :16].contiguous()
    for _ in range(rounds):
        y = C @ u
        y = y / y.norm(dim=1, keepdim=True).clamp_min(1e-30)
        g = y.transpose(1, 2) @ y
        g.diagonal(dim1=1, dim2=2).add_(1e-5)
        u = torch.linalg.solve_triangular(torch.linalg.cholesky_ex(g)[0].transpose(1, 2), y, upper=True, left=False)
    return u


def _query_directions(q, key, V, u):
    """For each head a matrix R: |q R - p R| = how differently two queries see the keys, in 16 numbers. INT8, columns as rows; the kernel reads the first 16 of 128. u: as in _follow()."""
    d = q.device
    kk = _swap(key.view(8, -1, 128))[:, _spread(V, 8192, d)].float()
    M = kk.transpose(1, 2) @ kk
    M /= M.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
    L = torch.linalg.cholesky_ex(M + 1e-4 * torch.eye(128, device=d))[0].repeat_interleave(8, 0)
    z = q[:, _spread(V, 4096, d)].float() @ L
    z /= z.norm(dim=2, keepdim=True).clamp_min(1e-20)
    z -= z.mean(1, keepdim=True)
    u = _follow(z.transpose(1, 2) @ z, u)
    R = torch.nn.functional.pad(L @ u, (0, 112)).transpose(1, 2)
    return _swap((R / R.abs().amax((1, 2), keepdim=True) * 127).round().to(torch.int8)).contiguous(), u


def _key_directions(key, q, sq, V, u):
    """[8, 128, 16]: the 16 numbers of a key by which keys are sorted, as the 8 query heads see them. u: as in _follow()."""
    d, at = key.device, _spread(V, 4096, key.device)
    s = (q[:, at].float() * sq[:, at, None]).view(8, -1, 128)
    c = s.transpose(1, 2) @ s / s.shape[1] / 128
    c.diagonal(dim1=1, dim2=2).add_(1e-5 * c.diagonal(dim1=1, dim2=2).mean(1, keepdim=True))
    root = torch.linalg.cholesky_ex(c)[0]
    z = _swap(key.view(8, -1, 128)[:, :V])[:, _spread(V, 8192, d)].float() @ root
    z = z - z.mean(1, keepdim=True)
    u = _follow(z.transpose(1, 2) @ z / z.shape[1], u)
    return root @ u, u


def _directions(kept, packed, V, level=None):
    """By what queries and keys are sorted. They are carried on from step to step until the first one below noise SETTLED, whose directions serve the rest of the clip."""
    if getattr(kept, "sorted_at", 1.) < SETTLED:
        return
    (kept.R, uq), (kept.look, uk) = _query_directions(packed[0], packed[2], V, getattr(kept, "uq", None)), _key_directions(packed[2], packed[0], packed[1], V, getattr(kept, "uk", None))
    kept.uq, kept.uk, kept.sorted_at = uq, uk, 1. if level is None else level          # last: without room for the lines above, all of this runs again


def _halves(V, device):
    """How _cut() cuts V rows: for each round the borders and the middles, then the last borders. Made once for each size."""
    if (V, device) not in _plans:
        up, cut, rounds = lambda x: torch.tensor(x, dtype=torch.int32, device=device), [0, V], []
        while max(b - a for a, b in zip(cut, cut[1:])) > 1024:
            mid = [a + (b - a + 128) // 256 * 128 for a, b in zip(cut, cut[1:])]
            rounds.append((len(mid), up(cut), up(mid)))
            cut = sorted({*cut, *mid})
        if len(_plans) > 7:
            _plans.clear()
        _plans[V, device] = rounds, len(cut) - 1, up(cut)
    return _plans[V, device]


def _cut(y, V):
    """y [H, V, 16] in 16 bits, lengths up to 1 -> places [H, V] in which neighbours are alike. Every part is cut along its own main direction, down to 1,024 rows, then by a tree."""
    d, H, go, i32 = y.device, len(y), lambda *a: _go("sort", *a), torch.int32
    order, chunks = torch.arange(V, dtype=i32, device=d).expand(H, -1).contiguous(), V // 128
    rounds, last, c_last = _halves(V, d)
    for parts, c, m in rounds:
        way = torch.empty((H, parts, 17), device=d)
        go("dirs", H * parts, 256, 83968, y, order, c, way, V, parts, CUTS)
        pos, hist, lim = torch.empty((H, V), dtype=torch.uint16, device=d), torch.zeros((H, parts, 1024), dtype=i32, device=d), torch.empty((H, parts, 2), dtype=i32, device=d)
        go("spread", H * _up(V, 4096), 256, 4096, y, order, c, way, pos, hist, V, parts)
        go("border", H * parts, 256, 4096, hist, c, m, lim, parts)
        count, new = torch.empty((H, chunks, 2), dtype=i32, device=d), torch.empty((H, V), dtype=i32, device=d)
        go("sides", _up(H * chunks, 8), 256, 0, pos, c, lim, count, V, parts, H)
        total = torch.zeros((H, chunks + 1, 2), dtype=i32, device=d)
        total[:, 1:] = count.cumsum(1, dtype=i32)
        go("move", _up(H * chunks, 8), 256, 0, pos, order, c, m, lim, total, new, V, parts, H)
        order = new
    go("tree2", H * last, 256, 42240, y, c_last.expand(H, -1).contiguous(), order, V, last, CUTS)
    return order


def _tables(packed, sinks, T, V, look):
    """Keys, values and their sizes in the order of the groups, and the mean of each group. packed: a list, emptied here."""
    q, sq, key, sk, v, sv, size = packed
    packed.clear()
    d, Tn, n, nb, g0 = q.device, q.shape[1], _up(T, 128), V // 128, V // 32
    G = _up(g0, 128) * 128
    y = torch.cat([_swap(key.view(8, Tn, 128)[g:g + 1, :V]).float() @ look[g:g + 1] for g in range(8)])
    z = y - y.mean(1, keepdim=True)
    order = _cut((z / z.abs().amax((1, 2), keepdim=True)).half().contiguous(), V)
    var = y.gather(1, order.long()[:, :, None].expand(-1, -1, 16)).view(8, g0, 32, 16).var(2, unbiased=False).sum(2) * sk.view(8, 1).square()
    bias = torch.full((8, G), -1e9, device=d)
    bias[:, :g0] = 5 + .5 * var.clamp_max(4) * math.log2(math.e)
    del y, z
    m, sv = T // 8 * 8, sv.view(8, 128)
    mu = (_swap(v.view(8, Tn, 128)[:, :m].reshape(8, -1, 8, 128).sum(1, dtype=torch.int32)).sum(1) * sv / m).contiguous()
    vs = ((127 * sv + mu.abs()) / 4).contiguous()                    # values are 8-bit floats up to 4, with their mean taken off
    if card() == 30:
        mu, vs = torch.zeros_like(mu), sv.contiguous()               # INT8 as they are
    K, V8 = torch.empty((8, Tn, 128), dtype=torch.int8, device=d), torch.empty((8, Tn, 128), dtype=torch.uint8, device=d)
    Kb, Vb = torch.zeros((8, G, 128), dtype=torch.int8, device=d), torch.zeros((8, G, 128), dtype=torch.uint8, device=d)
    _go("table", "arrange", 8 * Tn // 128, 256, 8192, key, v, order, sv.contiguous(), mu, vs, K, V8, Kb, Vb, T, Tn, V, G)
    S, SG = torch.empty((64, V), device=d), torch.full((64, G), -1e30, device=d)
    _go("table", "sizes", 64 * nb, 128, 0, size, order, S, SG, Tn, V, G)
    t = _struct(Tables, K=K, V=V8, Kb=Kb, Vb=Vb, Sk=sk.contiguous(), Skb=sk.contiguous(), Bias=bias, Size=S, SizeG=SG, Sink=sinks.float().contiguous(), T=T, Tn=Tn, Vn=V, G=G, n=n, nb=nb)
    return dict(t=t, q=q, sq=sq, vs=vs, mu=mu)


def _queries(tab, gate, R):
    """The order of the queries [64, n * 128], then mean query, scale, log2 of the gate and rows for the blocks of 128, and the same for their parts of 32."""
    t, q, sq = tab["t"], tab["q"], tab["sq"]
    d, n, nb, V = q.device, t.n, t.nb, t.nb * 128
    y = torch.empty((64, V, 16), dtype=torch.float16, device=d)
    _go("sort", "project", 64 * nb, 256, 16384, q, R, y, n, nb)
    rest = torch.arange(V, n * 128, dtype=torch.int32, device=d)
    rest[t.T - V:] = -1
    order = torch.cat([_cut(y, V), rest.expand(64, -1)], 1).contiguous()
    del y
    na, m = nb * 8, _up(nb * 8, 128) * 128
    a, sa, g = torch.empty((64, m, 128), dtype=torch.int8, device=d), torch.empty((64, m), device=d), torch.empty((64, na), device=d)
    _go("sort", "leaves", 64 * m // 128, 256, 0, q, sq, order, a, sa, gate, g, n, na, m, 64)
    out, most = [order], _up(nb, 128) * 128
    for name, rows, room in (("means", nb, most), ("means2", nb * 4, 4 * most)):
        b, sb = torch.empty((64, room, 128), dtype=torch.int8, device=d), torch.empty((64, room), device=d)
        _go("sort", name, 64 * room // 128, 256, 0, a, sa, b, sb, rows, m, room)
        out += [b, sb, g.view(64, rows, -1).mean(2).log2_().mul_(.5).contiguous(), room]
    return out


# ---- choosing

def _border(x, share):
    """x [64, m], share [64] -> for each row the threshold above which that share of x lies, to 1/64 (in log2) or better."""
    n, bins, low = (share.double() * x.shape[1]).long()[:, None], 8192, -96
    at = ((x - low) * 64).clamp_(0, bins - 1).long()
    much = torch.zeros((len(x), bins), device=x.device).scatter_add_(1, at, torch.ones((), device=x.device).expand_as(at)).flip(1).double()       # the highest first
    above = much.cumsum(1)
    j = torch.searchsorted(above, n.double(), right=True).clamp_(max=bins - 1)
    inside = (n - above.gather(1, j) + much.gather(1, j)) / much.gather(1, j).clamp_min(1)
    y = (low + (bins - j - inside) / 64).float()
    return torch.where(n <= 0, 1e9, torch.where((n >= x.shape[1]) | (j == bins - 1), -1e9, y))[:, 0]


def _thresholds(tab, qs, read, chosen, blocks=48):
    """For each head: from which log2 of weight x value x gate on a block reads a group, and a part takes a key, so that they get the shares `read` and `chosen`. From a sample, all heads at once,
    and nothing here waits for the card."""
    t, d, l2 = tab["t"], tab["q"].device, math.log(2)
    kept, G = t.keep, t.Vn // 32
    _, b, sb, g, _, b4, sb4, g4, _ = qs
    some = _spread(G, min(t.Vn, int(SAMPLE)) // 32, d)
    rows = (some[:, None] * 32 + torch.arange(32, device=d)).view(-1)
    own = lambda x, s: (x.float() * s.view(8, 1, 1)).transpose(1, 2)
    Kb, K = own(kept["Kb"][:, :G], kept["Skb"]), own(kept["K"][:, rows], kept["Sk"])
    bias, sink = kept["Bias"][:, None, :G].repeat_interleave(8, 0), kept["Sink"].view(64, 1, 1) * math.log2(math.e)

    def look(b, sb, g, nb):
        at = _spread(nb, min(blocks, nb), d)
        f = (b[:, at].float() * (sb[:, at, None] * LOG)).view(8, -1, 128)
        e = (f @ Kb).view(64, len(at), G) + bias
        exact = [torch.logsumexp((f @ own(kept["K"][:, a:min(a + TAIL, t.T)], kept["Sk"])).view(64, len(at), -1) * l2, 2, keepdim=True) / l2 for a in range(t.Vn, t.T, TAIL)]      # in parts: references can be many
        Z = torch.logsumexp(torch.cat((e, *exact, sink.expand(64, len(at), 1)), 2) * l2, 2, keepdim=True) / l2 - g[:, at, None]
        return f, Z, e - Z + kept["SizeG"][:, None, :G]

    rg = look(b, sb, g, t.nb)[2].flatten(1)
    groups = _border(rg, read)
    f, Z, rg = look(b4, sb4, g4, 4 * t.nb)
    met = rg[:, :, some] > _border(rg.flatten(1), read)[:, None, None]
    rk = (f @ K).view(64, f.shape[1] // 8, -1) - Z + kept["Size"][:, None, rows]
    rk = rk.masked_fill_(~met.repeat_interleave(32, 2), -1e9).flatten(1)
    single = _border(rk, chosen)
    return groups, single


def _lists(t, d, keys, groups):
    """Room for the choice of one key head. keys, groups: mean number per block.
    GChunk, GList and Marks.Taken begin at zero: when the room is too small, keysb1 leaves some of them unwritten, and near4 takes places on the card from them before Next is read."""
    N, wide, gwide = 8 * t.nb, t.Vn // 512 + 4, t.G // 128 + 2
    room, groom = int(N * (keys / 512 + 1)), int(N * (groups / 128 + 1))
    iz = lambda *s: torch.zeros(s, dtype=torch.int32, device=d)
    ie = lambda *s: torch.empty(s, dtype=torch.int32, device=d)
    fe = lambda *s: torch.empty(s, device=d)
    return _struct(Lists, Next=iz(2), KChunk=ie(N, wide), KList=ie(room, 512), KCount=iz(8, t.nb), GChunk=iz(N, gwide), GList=iz(groom, 128), GCount=iz(8, t.nb),
                   GRest=torch.empty((groom, 128, 4), dtype=torch.float16, device=d), RU=fe(N, 4), RM=fe(N, 4), RN=fe(N, 4, 128), wide=wide, gwide=gwide, room=room, groom=groom)


def _marks(t, d, rows, l):
    ng, tiles = t.G // 128, rows // 32
    ie, fe = lambda *s: torch.empty(s, dtype=torch.int32, device=d), lambda *s: torch.empty(s, device=d)
    return _struct(Marks, Loose=ie(8, tiles, ng, 32, 4), Look=ie(8, tiles, ng, 128, 4), Any=ie(8, tiles, ng, 4), BU=fe(8, t.nb), BM=fe(8, t.nb), BN=fe(8, t.nb, 128),
                   Work=ie(8 * tiles), Order=ie(8 * tiles), Count=torch.zeros(1, dtype=torch.int32, device=d), Taken=torch.zeros((l.groom, 128, 4), dtype=torch.int32, device=d), ng=ng, tiles=tiles)


def _lm_slice(base_l, base_mk, count, rows_b):
    """Zero-allocation contiguous view of backing (base_l, base_mk) for a smaller span count <= cap_nb, tiles <= cap_tiles."""
    N, ng, tiles = 8 * count, base_mk.ng, rows_b // 32
    lk, mk = base_l.keep, base_mk.keep
    l_v = _struct(Lists, Next=lk["Next"], KChunk=lk["KChunk"][:N], KList=lk["KList"], KCount=lk["KCount"].view(-1)[:N].view(8, count),
                  GChunk=lk["GChunk"][:N], GList=lk["GList"], GCount=lk["GCount"].view(-1)[:N].view(8, count), GRest=lk["GRest"],
                  RU=lk["RU"][:N], RM=lk["RM"][:N], RN=lk["RN"][:N], wide=base_l.wide, gwide=base_l.gwide, room=base_l.room, groom=base_l.groom)
    mk_v = _struct(Marks, Loose=mk["Loose"].view(-1)[:8 * tiles * ng * 32 * 4].view(8, tiles, ng, 32, 4),
                   Look=mk["Look"].view(-1)[:8 * tiles * ng * 128 * 4].view(8, tiles, ng, 128, 4),
                   Any=mk["Any"].view(-1)[:8 * tiles * ng * 4].view(8, tiles, ng, 4),
                   BU=mk["BU"].view(-1)[:N].view(8, count), BM=mk["BM"].view(-1)[:N].view(8, count), BN=mk["BN"].view(-1)[:N * 128].view(8, count, 128),
                   Work=mk["Work"][:8 * tiles], Order=mk["Order"][:8 * tiles], Count=mk["Count"], Taken=mk["Taken"], ng=ng, tiles=tiles)
    return l_v, mk_v


def _map(x, rows, box):
    """The map with which the card copies boxes of `box` rows of 128 bytes; the pieces of row j land at c ^ (j & 7)."""
    raw = ctypes.create_string_buffer(192)
    m = (ctypes.c_char * 128).from_buffer(raw, -ctypes.addressof(raw) % 64)
    m.keep = raw
    cu._ck(cu._d().cuTensorMapEncodeTiled(ctypes.byref(m), 0, 2, P(x.data_ptr()), (ctypes.c_uint64 * 2)(128, rows), (ctypes.c_uint64 * 1)(128), (ctypes.c_uint32 * 2)(128, box),
                                          (ctypes.c_uint32 * 2)(1, 1), 0, 3, 2, 0), "cuTensorMapEncodeTiled")
    return m


def _choose(t, keys_map, qs, l, mk, groups, single, kv):
    _, b, sb, g, mb, b4, sb4, g4, mb4 = qs
    _go("pick", "loose", 8 * mb // 128, 256, 2 * (2 * 16384 + 1536) + 32, t, l, mk, b, sb, g, groups, kv, mb)
    _go("pick", "whole", 8 * mb4 // 128, 256, 2 * (2 * 16384 + 1536) + 32, t, l, mk, b4, sb4, g4, groups, kv, mb4)
    for n in ("Next", "KCount", "GCount"):
        l.keep[n].zero_()
    mk.keep["Count"].zero_()
    mk.keep["Order"].copy_(mk.keep["Work"].argsort(descending=True, stable=True))
    if keys_map is None:
        _go("pick", "keysb1", min(170, 8 * mk.tiles), 256, 3 * 18432 + 16 + 16 * mk.ng, t, l, mk, b4, sb4, g4, single, kv, mb4)
    else:
        at, unit, units = (torch.empty(s, dtype=torch.int32, device=b.device) for s in ((8 * mk.tiles, mk.ng, 32), (8 * mk.tiles * 64, 4), 1))
        units.zero_()
        _go("units", "units", mk.tiles, 256, 0, t, l, mk, at, unit, units, UNITS)
        _go("units", "keysu1", 170, 288, 5 * 18432 + 80, t, l, mk, keys_map, b4, sb4, g4, single, unit, at, units, P(0), kv, mb4)
    _go("pick", "pack4b", 8 * t.nb, 128, 0, l, mk)


def exact_rows(q, sq, key, sk, v, sinks, gate, T, V, first):
    """[(first row, their results)] of the exact queries: sound, text, references and the last few tokens of the video, then the first tokens. With the kernel of full attention, which takes values
    with 8 even bits: ours for the chosen keys has 8-bit floats, and those cost sound almost twice the error. key, sk: from pack_keys(). v [8, T, 128] BF16. Many rows wait in RAM."""
    n, sinks, (v8, sv), made = key.shape[1], sinks.float().contiguous(), k.pack(v, True), []
    sk = sk.view(8, 1).expand(8, n).contiguous()
    for a, b in [(a, min(end, a + ROWS)) for start, end in ((V, T), (0, first)) for a in range(start, end, ROWS)]:
        part = slice(a, _up(b, 128) * 128)
        rows = k.attend_part(q[:, part].contiguous(), sq[:, part].contiguous(), key, sk, v8, sv, sinks, T, gate[a:b].contiguous())
        made.append((a, rows if T - V + first <= 4 * ROWS else rows.cpu()))
    return made


def _exact(tab, order, gate, out, first=0, ranges=4):
    """The rows of the exact queries, against all keys: sound, text, references and the last few tokens of the video, then the first tokens (a multiple of 128). In parts, because references can be many. Changes order."""
    t, d = tab["t"], gate.device
    maps, tiles = ([_map(t.keep[n], 8 * t.Tn, 64) for n in "KV"], 4) if card() == 50 else ([], 3)
    order[:, :first] = torch.arange(first, dtype=torch.int32, device=d)                                    # in their own order, over what the lists gave them
    for at, end in [(z, e) for a, e in ((t.nb, t.n), (0, first // 128)) for z in range(a, e, TAIL // 128)]:
        groups = min(TAIL // 128, end - at) * 4
        N, part = 8 * groups * ranges * 8 * 32, _struct(Tables, **{**t.keep, "nb": at})                 # the two kernels begin at block nb
        g = _struct(Long, M=torch.empty(N, device=d), L=torch.empty(N, device=d), O=torch.empty((N, 64), dtype=torch.int32, device=d), Count=torch.zeros(1, dtype=torch.int32, device=d),
                    groups=groups, ranges=ranges, per=_up(_up(t.T, 64), ranges))
        _go("pick", "long_", min(170, 8 * groups * ranges), 256, tiles * 16384 + 1024 + 32768, part, g, *maps, tab["q"], tab["sq"], order)
        _go("pick", "long_end", 64 * groups * 32 // 8, 256, 0, part, g, order, gate, tab["vs"], tab["mu"], out)


def _exact_stream(safe, tab, order, gate, take_exact, first=0, ranges=4):
    """_exact() writing each <= TAIL-row chunk into a compact [count, 8192] BF16 buffer (~33 MB) and handing it to take_exact(base, out_chunk)."""
    t, d = tab["t"], gate.device
    maps, tiles = ([_map(t.keep[n], 8 * t.Tn, 64) for n in "KV"], 4) if card() == 50 else ([], 3)
    order[:, :first] = torch.arange(first, dtype=torch.int32, device=d)
    spans = [(z, min(e, z + TAIL // 128)) for a, e in ((t.nb, t.n), (0, first // 128)) for z in range(a, e, TAIL // 128)]
    for at, stop in spans:
        blocks = stop - at
        groups, base = blocks * 4, at * 128
        count = min(t.T, base + blocks * 128) - base
        if count <= 0:
            continue

        def chunk_work():
            N, part = 8 * groups * ranges * 8 * 32, _struct(Tables, **{**t.keep, "nb": at})
            g = _struct(Long, M=torch.empty(N, device=d), L=torch.empty(N, device=d), O=torch.empty((N, 64), dtype=torch.int32, device=d), Count=torch.zeros(1, dtype=torch.int32, device=d),
                        groups=groups, ranges=ranges, per=_up(_up(t.T, 64), ranges))
            _go("pick", "long_", min(170, 8 * groups * ranges), 256, tiles * 16384 + 1024 + 32768, part, g, *maps, tab["q"], tab["sq"], order)
            local_perm = torch.arange(blocks * 128, dtype=torch.int32, device=d)
            if count < blocks * 128:
                local_perm[count:] = -1
            local_perm = local_perm.expand(64, -1).contiguous()
            part_local = _struct(Tables, **{**t.keep, "n": blocks, "nb": 0})
            out_chunk = torch.empty((count, 8192), dtype=torch.bfloat16, device=d)
            _go("pick", "long_end", 64 * groups * 32 // 8, 256, 0, part_local, g, local_perm, gate[base:base + count], tab["vs"], tab["mu"], out_chunk)
            return out_chunk
        out_chunk = safe(chunk_work)
        take_exact(base, out_chunk)
        del out_chunk


def run(packed, sinks, T, V, gate, read, chosen, kept, level, first=0, exact=True):
    """packed: queries INT8 [64, n * 128, 128] and scales, keys and scale, values and scales, value sizes. V: tokens of the clip's own video, a multiple of 128; all behind them are exact, and so are the first ones, also a multiple of 128. kept: a namespace for this layer and clip.
    -> [T, 8192] BF16 and, for each head, the share of the video keys that a block took."""
    d, packed = gate.device, list(packed)
    fresh = getattr(kept, "level", None) != level                    # once per noise level: some samplers run the model twice there
    if fresh:
        kept.level = None
        _directions(kept, packed, V, level)
    tab = _tables(packed, sinks, T, V, kept.look)
    qs, t = _queries(tab, gate, kept.R), tab["t"]
    if fresh:
        read, chosen = (x.to(d, copy=True) for x in (read, chosen))
        kept.thr = _thresholds(tab, qs, read, chosen)
        most = lambda x: float(x.view(8, 8).mean(1).max())
        kept.room, kept.level = [min(1.05, 2.2 * most(chosen) + .002) * V, min(1., 1.6 * most(read) + .02) * t.G], level
    out, share, todo, again = torch.empty((T, 8192), dtype=torch.bfloat16, device=d), torch.zeros(8, 8, device=d), list(range(8)), 0
    keys_map = _map(t.keep["K"], 8 * t.Tn, 32) if card() == 50 else None
    while todo:
        l = _lists(t, d, *kept.room)
        mk, seen = _marks(t, d, qs[4], l), []
        for kv in todo:
            _choose(t, keys_map, qs, l, mk, *kept.thr, kv)
            _go("near", "near4", 8 * t.nb, 128, 3 * 16384 + 1024, t, l, tab["q"], tab["sq"], qs[0], gate, tab["vs"], tab["mu"], out, kv)
            share[kv] = l.keep["KCount"].float().mean(1) / V
            seen.append(l.keep["Next"].clone())
        seen = torch.stack(seen).tolist()
        todo = [kv for kv, (a, b) in zip(todo, seen) if a > l.room or b > l.groom]           # their lists were too small: once more with larger ones
        if todo:
            again += 1
            if again == 12:
                raise RuntimeError("Mamad-Attn: the lists of keys do not get large enough.")
            need, N = [max(z[j] for z in seen) for j in (0, 1)], 8 * t.nb
            kept.room = [max(1.3 * kept.room[j], 1.3 * need[j] / N * n) if need[j] > there else kept.room[j] for j, (n, there) in enumerate(((512, l.room), (128, l.groom)))]
        del l, mk
    if exact:
        _exact(tab, qs[0], gate, out, first)
    return out, share.view(64)


def run_ranges(safe, packed, sinks, T, V, gate, read, chosen, kept, level, take, first=0, rows=90112, exact=None):
    """run() for clips that leave little room on the card. All queries are sorted together, then their blocks go in ranges of at most `rows` tokens, and of fewer where the card has no room for that: the result is the same.
    safe(work): work(), again with more room if the card's memory runs out. packed: a list, emptied here. exact: from exact_rows(). take(out): gets the result [T, 8192] BF16 when nothing else is needed any more.
    -> for each head, the share of the video keys that a block took."""
    d, fresh = gate.device, getattr(kept, "level", None) != level
    if fresh:
        kept.level = None
        safe(lambda: _directions(kept, packed, V, level))
    tab = safe(lambda: _tables(list(packed), sinks, T, V, kept.look))
    packed.clear()
    t = tab["t"]

    wanted = [x.to(d, copy=True) for x in (read, chosen)]

    def sort():
        x = _queries(tab, gate, kept.R)
        if fresh:
            kept.thr = _thresholds(tab, x, *wanted)
        return x
    order, *means = safe(sort)
    if fresh:
        most = lambda x: float(x.view(8, 8).mean(1).max())
        kept.room, kept.level = [min(1.05, 1.4 * most(wanted[1]) + .002) * V, min(1., 1.2 * most(wanted[0]) + .02) * t.G], level       # little: the lists of a head with many keys take gigabytes. A range that finds too little gets more
    stream = getattr(take, "kv_stream", None)
    if stream is not None:
        return _run_ranges_kv(safe, tab, t, order, means, T, V, gate, kept, stream, first, rows, exact)
    out = safe(lambda: torch.empty((T, 8192), dtype=torch.bfloat16, device=d))

    def one(a, b):
        first, count, qs = a // 128, (b - a) // 128, [order[:, a:]]                     # rows count from the clip's first token, blocks from a
        tt = _struct(Tables, **{**t.keep, "nb": count})
        for per, (x, sx, gx, _) in zip((1, 4), (means[:4], means[4:])):
            room, part = _up(count, 128) * 128 * per, slice(first * per, (first + count) * per)
            y, sy = torch.zeros((64, room, 128), dtype=torch.int8, device=d), torch.ones((64, room), device=d)
            y[:, :count * per], sy[:, :count * per] = x[:, part], sx[:, part]
            qs += [y, sy, gx[:, part].contiguous(), room]
        share, todo, again = torch.zeros(8, 8, device=d), list(range(8)), 0
        keys_map = _map(t.keep["K"], 8 * t.Tn, 32) if card() == 50 else None
        while todo:
            l = _lists(tt, d, *kept.room)
            mk, seen = _marks(tt, d, qs[4], l), []
            for kv in todo:
                _choose(tt, keys_map, qs, l, mk, *kept.thr, kv)
                _go("near", "near4", 8 * count, 128, 3 * 16384 + 1024, tt, l, tab["q"], tab["sq"], qs[0], gate, tab["vs"], tab["mu"], out, kv)
                share[kv] = l.keep["KCount"].float().mean(1) / V
                seen.append(l.keep["Next"].clone())
            seen = torch.stack(seen).tolist()
            todo = [kv for kv, (x, y) in zip(todo, seen) if x > l.room or y > l.groom]           # their lists were too small: once more with larger ones
            if todo:
                again += 1
                if again == 12:
                    raise RuntimeError("Mamad-Attn: the lists of keys do not get large enough.")
                need, N = [max(z[j] for z in seen) for j in (0, 1)], 8 * count
                kept.room = [max(1.15 * kept.room[j], 1.1 * need[j] / N * n) if need[j] > there else kept.room[j] for j, (n, there) in enumerate(((512, l.room), (128, l.groom)))]
            del l, mk
        return share

    total, a, step = torch.zeros(8, 8, device=d), 0, min(getattr(kept, "step", V), _up(_up(V, _up(V, rows)), 128) * 128)
    while a < V:
        b = min(V, a + step)
        try:
            total += safe(lambda: one(a, b)) * ((b - a) / V)
        except torch.cuda.OutOfMemoryError as e:
            if step <= 8192:
                raise
            traceback.clear_frames(e.__traceback__)                  # they hold the lists
            kept.step = step = _up(step // 2, 128) * 128             # also in the steps that follow
            continue
        a = b
    if exact is None:
        safe(lambda: _exact(tab, order, gate, out, first))
    for a, part in exact or ():
        out[a:a + len(part)] = part
    tab.clear()
    means.clear()
    del t, order
    take(out)
    return total.view(64)


def _run_ranges_kv(safe, tab, t, order, means, T, V, gate, kept, stream, first, rows, exact=None):
    """Streamed KV-group path for run_ranges(): holds only one [V, 1024] BF16 buffer (0.70 GB instead of 5.63 GB at 30 s 720p)
    and quantizes each KV group directly into the caller's INT8 output before running exact tail + first-frame chunks.
    Reuses capacity-sized _lists/_marks and qs buffers across unequal spans (e.g. 668/667) and defers Next.tolist() to 1 sync per KV group."""
    prepare, take_kv, take_exact, take_done = stream
    d = gate.device
    prepare()
    out_kv = safe(lambda: torch.empty((V, 1024), dtype=torch.bfloat16, device=d))
    keys_map = _map(t.keep["K"], 8 * t.Tn, 32) if card() == 50 else None
    use_3cta = _flag("MAGI2_NEAR_3CTA", False) and has_fn("near", "near4_kv_3cta")
    near_fn, near_smem = ("near4_kv_3cta", 2 * 16384 + 1024) if use_3cta else ("near4_kv", 3 * 16384 + 1024)
    lm_cache, qs_cache = [None], [None]

    def drop_lm():
        lm_cache[0] = None
        qs_cache[0] = None

    def get_lm(cap_nb, cap_rows_b, count, rows_b, room_key):
        cur = lm_cache[0]
        if cur is not None:
            c_cap, c_tiles, c_key, base_l, base_mk = cur
            if c_key == room_key and count <= c_cap and (rows_b // 32) <= c_tiles:
                if count == c_cap and (rows_b // 32) == c_tiles:
                    return base_l, base_mk
                if isinstance(base_l, Lists) and isinstance(base_mk, Marks):
                    return _lm_slice(base_l, base_mk, count, rows_b)
        cur = base_l = base_mk = None
        lm_cache[0] = None
        alloc_nb = cap_nb if isinstance(t, Tables) else count
        alloc_rows = cap_rows_b if alloc_nb == cap_nb else rows_b
        tt_cap = _struct(Tables, **{**t.keep, "nb": alloc_nb})
        base_l = _lists(tt_cap, d, *kept.room)
        base_mk = _marks(tt_cap, d, alloc_rows, base_l)
        if not (isinstance(base_l, Lists) and isinstance(base_mk, Marks)) and alloc_nb != count:
            base_l = base_mk = None
            tt_exact = _struct(Tables, **{**t.keep, "nb": count})
            base_l = _lists(tt_exact, d, *kept.room)
            base_mk = _marks(tt_exact, d, rows_b, base_l)
            lm_cache[0] = (count, rows_b // 32, room_key, base_l, base_mk)
            return base_l, base_mk
        lm_cache[0] = (alloc_nb, alloc_rows // 32, room_key, base_l, base_mk)
        if count == alloc_nb and rows_b == alloc_rows:
            return base_l, base_mk
        return _lm_slice(base_l, base_mk, count, rows_b)

    def get_qs(cap_nb, kv, a, b):
        first_b, count = a // 128, (b - a) // 128
        cur = qs_cache[0]
        if cur is None or cur[0] < cap_nb:
            cur = None
            qs_cache[0] = None
            r1 = _up(cap_nb, 128) * 128
            r4 = r1 * 4
            cur = (cap_nb,
                   torch.empty((64, r1, 128), dtype=torch.int8, device=d), torch.empty((64, r1), device=d), torch.empty((64, cap_nb), device=d),
                   torch.empty((64, r4, 128), dtype=torch.int8, device=d), torch.empty((64, r4), device=d), torch.empty((64, cap_nb * 4), device=d))
            qs_cache[0] = cur
        _, by1, bsy1, bg1, by4, bsy4, bg4 = cur
        s = slice(kv * 8, kv * 8 + 8)
        qs = [order[:, a:]]
        for per, (x, sx, gx, _), (by, bsy, bg) in zip((1, 4), (means[:4], means[4:]), ((by1, bsy1, bg1), (by4, bsy4, bg4))):
            room, part = _up(count, 128) * 128 * per, slice(first_b * per, (first_b + count) * per)
            y = by.view(-1)[:64 * room * 128].view(64, room, 128)
            sy = bsy.view(-1)[:64 * room].view(64, room)
            g = bg.view(-1)[:64 * count * per].view(64, count * per)
            y[s, :count * per].copy_(x[s, part])
            sy[s, :count * per].copy_(sx[s, part])
            if count * per < room:
                y[s, count * per:].zero_()
                sy[s, count * per:].fill_(1.)
            g[s].copy_(gx[s, part])
            qs += [y, sy, g, room]
        return qs

    def run_span(kv, a, b, cap_nb, cap_rows_b, room_key, seen_slot, share_slot):
        l = mk = None
        try:
            count = (b - a) // 128
            rows_b = _up(count, 128) * 128
            tt = _struct(Tables, **{**t.keep, "nb": count})
            qs = get_qs(cap_nb, kv, a, b)
            l, mk = get_lm(cap_nb, cap_rows_b, count, rows_b, room_key)
            _choose(tt, keys_map, qs, l, mk, *kept.thr, kv)
            _go("near", near_fn, 8 * count, 128, near_smem, tt, l, tab["q"], tab["sq"], qs[0], gate, tab["vs"], tab["mu"], out_kv, kv, 8, kv * 8)
            seen_slot.copy_(l.keep["Next"])
            share_slot.copy_(l.keep["KCount"].float().mean(1))
            return l.room, l.groom
        except torch.cuda.OutOfMemoryError:
            l = mk = None
            drop_lm()
            raise

    total, step = torch.zeros(8, 8, device=d), min(getattr(kept, "step", V), _up(_up(V, _up(V, rows)), 128) * 128)
    for kv in range(8):
        while True:
            spans = [(a, min(V, a + step)) for a in range(0, V, step)]
            n_spans = len(spans)
            if not n_spans:
                break
            cap_nb = max((b - a) // 128 for a, b in spans)
            cap_rows_b = _up(cap_nb, 128) * 128
            seen_gpu = torch.zeros((n_spans, 2), dtype=torch.int32, device=d)
            share_gpu = torch.zeros((n_spans, 8), device=d)
            oom, again, todo = False, 0, list(range(n_spans))
            while todo:
                room_key = tuple(kept.room)
                limits = {}
                for si in todo:
                    a, b = spans[si]
                    try:
                        limits[si] = safe(lambda: run_span(kv, a, b, cap_nb, cap_rows_b, room_key, seen_gpu[si], share_gpu[si]))
                    except torch.cuda.OutOfMemoryError as e:
                        drop_lm()
                        if step <= 8192:
                            raise
                        traceback.clear_frames(e.__traceback__)
                        kept.step = step = _up(step // 2, 128) * 128
                        oom = True
                        break
                if oom:
                    break
                # Single host sync per KV group (instead of 1 per span).
                seen_all = seen_gpu.tolist()
                bad = [si for si in todo if seen_all[si][0] > limits[si][0] or seen_all[si][1] > limits[si][1]]
                if not bad:
                    break
                again += 1
                if again == 12:
                    drop_lm()
                    raise RuntimeError("Mamad-Attn: the lists of keys do not get large enough.")
                new_room = list(kept.room)
                for j, n_mul in enumerate((512, 128)):
                    grow = [1.1 * seen_all[si][j] / (8 * ((spans[si][1] - spans[si][0]) // 128)) * n_mul
                            for si in bad if seen_all[si][j] > limits[si][j]]
                    if grow:
                        new_room[j] = max(1.15 * new_room[j], max(grow))
                kept.room = new_room
                drop_lm()
                todo = bad
            if not oom:
                total[kv] = sum(share_gpu[si] * ((b - a) / V) for si, (a, b) in enumerate(spans)) / V
                break
        if kv == 7:
            drop_lm()
        take_kv(kv, out_kv)
    drop_lm()
    del out_kv
    if exact is None:
        _exact_stream(safe, tab, order, gate, take_exact, first)
    for a, part in exact or ():
        take_exact(a, part.to(d))
    tab.clear()
    means.clear()
    del t, order
    take_done()
    return total.view(64)


# ---- in the clip

def first_frame(clip):
    """Tokens of the first latent frame, up to a multiple of 128. It is a picture alone: approximated, it got pale spots."""
    return min(_up(clip.grid[1] * clip.grid[2], 128) * 128, clip.V // 128 * 128)


def pairs(share, V, T, first):
    """The part of all pairs that was exact. share: of the video keys, for each head."""
    return ((V - first) * (share.mean() * V + T - V) + (T - V + first) * T) / T ** 2


def table(s, V):
    """The file with the shares for a clip of V picture tokens. Only the length decides, so that a clip is the same on every card. s: the clip's sparse.Sparse, for the line in the report."""
    name = LONG if V >= LONG_FROM else SHARES
    if name == LONG and not getattr(s, "long", True):
        s.long = True
        s.say(f"Attention: Mamad-Attn uses its table for long clips ({name}), because this clip has {V:,} picture tokens. It is for {LONG_FROM:,} or more.")
    return name


def shares(level, layer, name=None):
    """How many groups and keys each head gets [64], [64]. More noise needs more keys: between two noise levels of the file it is a straight line, beyond the last one the last one."""
    name = name or SHARES
    if name not in _shares:
        file = SafeFile(os.path.join(HERE, name))
        _shares[name] = {n: file.tensor(n).clone() for n in ("levels", "layers", "read", "chosen")}
    kept = _shares[name]
    levels, layers = kept["levels"].tolist(), kept["layers"].tolist()       # the levels rise
    j = min(range(len(layers)), key=lambda j: abs(layers[j] - layer))
    above = next((i for i, v in enumerate(levels) if v >= level - 1e-4), len(levels) - 1)
    if not above or level >= levels[above] - 1e-4:
        return kept["read"][above, j], kept["chosen"][above, j]
    part = (level - levels[above - 1]) / (levels[above] - levels[above - 1])
    return tuple(torch.lerp(kept[n][above - 1, j], kept[n][above, j], part) for n in ("read", "chosen"))


def fits(layer, clip):
    """Whether it can work here at all: one matrix for video, sound and text (layers 2 to 37), and enough video to sort."""
    return layer.qkv.mods == layer.proj.mods == len(layer.gate) == len(layer.q_norm) == 1 and clip.V >= (SMALLEST if getattr(getattr(clip, "sparse", None), "plain", False) else LEAST)


def branch(layer, x, clip, gate, run):
    """x [T, 6144] -> the result of the attention [T, 8192] before the output matrix. Leaves x alone."""
    s, sizes, T, d = clip.sparse, clip.sizes, len(x), x.device
    V, n = clip.V // 128 * 128, _up(T, 128)                          # reference pictures and videos stand behind the clip's own video: exact, like sound and text
    lora = (getattr(layer, "lora", None) or {}).get("attention.linear_qkv")
    more = (lora.down(x, sizes, layer.norm), lora.part()[1]) if lora else None
    xq, sx = k.quant_in(x, layer.norm, sizes)
    (w, sw), q_norm, k_norm = layer.qkv(), layer.q_norm[0].contiguous(), layer.k_norm[0].contiguous()
    key, v = x.new_empty((8, T, 128)), x.new_empty((8, T, 128))
    q, sq = k.queries8(xq, sx, w, sw, q_norm, clip.rope, more)
    raw = k.mm8(xq, sx, w[8192:9216], sw[8192:9216])
    k.norm_rope(k.lora_out(more[0], more[1][8192:9216], raw) if lora else raw, 0, 8, k_norm, clip.rope, key, 0)
    v.copy_(k.values16(xq, sx, w, sw, more).view(T, 8, 128).transpose(0, 1))
    del xq, sx, more, raw
    kept = cu.moved(s.kept.get(layer.i, SimpleNamespace()), d)
    try:
        if not hasattr(kept, "size"):
            kept.size = value_matrix(*layer.proj())
        first, (key, sk) = first_frame(clip), pack_keys(key, layer.k_norm[0])
        rows = exact_rows(q, sq, key, sk, v, layer.sinks, gate, T, V, first) if run is globals()["run"] else []
        packed = [q, sq, key, sk, *pack_values(v), value_sizes(v, kept.size, V, n)]
        del q, sq, key, sk, v
        read, chosen = shares(s.level, layer.i, table(s, clip.V))
        out, share = run(packed, layer.sinks, T, V, gate, read, chosen, kept, s.level, first, **({"exact": False} if rows else {}))
        for a, part in rows:
            out[a:a + len(part)] = part
        s.shares.append(pairs(share, V, T, first))
        return out
    finally:
        s.kept[layer.i] = cu.moved(kept, "cpu")


def output(layer, out, x, sizes):
    """The output matrix, written into x."""
    lora = (getattr(layer, "lora", None) or {}).get("attention.linear_proj")
    more = lora.down(out, sizes) if lora else None
    xq, sx = k.quant_blocks(out)
    k.mm8(xq, sx, *layer.proj(), dst=x, bm=256)
    return lora.up(more, x, sizes) if lora else x


def attention(layer, x, clip, run=run):
    """The same as model.attention, with the pairs chosen. x [T, 6144] -> [T, 6144], in place. run: another way to compute it (mamad_any.py)."""
    if not fits(layer, clip):
        from .model import attention as full
        return full(layer, x, clip)
    gate = torch.empty((len(x), 64), device=x.device)
    start = 0
    for kind, n in enumerate(clip.sizes if len(layer.gate) > 1 else [len(x)]):
        k.gates(x[start:start + n], layer.gate[kind], gate[start:start + n])
        start += n
    out = branch(layer, x, clip, gate, run)
    check(layer, x, clip, gate, out)                                 # x is still the input: a wrong result can be thrown away
    return output(layer, out, x, clip.sizes)

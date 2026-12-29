"""The GPU kernels around the experts: routing, residual mixing, INT8 matrix products and attention.

attn.cubin and mix.cubin are machine code for the RTX 50 cards, compiled from kernels/*.cu. The others are Triton and are compiled by PyTorch at first use."""
import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .cu import Module

HERE = os.path.dirname(os.path.abspath(__file__))
_modules = {}


def cuda(name):
    """The compiled kernels of name.cu, loaded once."""
    if name not in _modules:
        with open(os.path.join(HERE, f"{name}.cubin"), "rb") as f:
            _modules[name] = Module(f.read())
    return _modules[name]


@triton.jit
def _route_k(X, R, B, Ids, Wt, T, H, scale, BM: tl.constexpr, BK: tl.constexpr):
    h = tl.program_id(1)
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    c, k, j8 = tl.arange(0, 256), tl.arange(0, BK), tl.arange(0, 8)
    m = row < T
    xp = X + (row[:, None].to(tl.int64) * H + h) * 512 + k[None, :]
    rp = R + (h * 256 + c[:, None]) * 512 + k[None, :]
    acc = tl.zeros((BM, 256), tl.float32)
    for t in range(0, 512, BK):
        acc = tl.dot(tl.load(xp + t, mask=m[:, None], other=0.0), tl.trans(tl.load(rp + t)), acc)
    s = tl.sigmoid(acc)
    key = s + tl.load(B + h * 256 + c)[None, :]
    ids = tl.zeros((BM, 8), tl.int32)
    ws = tl.zeros((BM, 8), tl.float32)
    for j in tl.static_range(0, 8):
        i = tl.argmax(key, axis=1).to(tl.int32)
        hit = c[None, :] == i[:, None]
        w = tl.sum(tl.where(hit, s, 0.0), axis=1)
        key = tl.where(hit, float("-inf"), key)
        ids = tl.where(j8[None, :] == j, i[:, None], ids)
        ws = tl.where(j8[None, :] == j, w[:, None], ws)
    ws = ws / tl.maximum(tl.sum(ws, axis=1), 1e-12)[:, None] * scale
    at = (h * T + row[:, None]) * 8 + j8[None, :]
    tl.store(Ids + at, ids.to(tl.uint8), mask=m[:, None])
    tl.store(Wt + at, ws, mask=m[:, None])


@triton.jit
def _hist_k(Ids, C, T, nb, B: tl.constexpr):
    b, h = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, B * 8)
    m = b * B + i // 8 < T
    n = tl.histogram(tl.load(Ids + (h * T + b * B) * 8 + i, mask=m, other=0).to(tl.int32), 256, mask=m)
    tl.store(C + (h * 256 + tl.arange(0, 256)) * nb + b, n)


@triton.jit
def _scatter_k(Ids, Wt, Off, Tok, W, T, nb, B: tl.constexpr):
    b, h = tl.program_id(0), tl.program_id(1)
    N: tl.constexpr = B * 8
    i = tl.arange(0, N)
    m = b * B + i // 8 < T
    at = (h * T + b * B) * 8 + i
    e = tl.load(Ids + at, mask=m, other=0).to(tl.int32)
    off = tl.load(Off + (h * 256 + e) * nb + b, mask=m, other=0)
    before = (e[:, None] == e[None, :]) & (i[:, None] // 8 > i[None, :] // 8)
    pos = h * T * 8 + off + tl.sum(before.to(tl.int32), axis=1)
    tl.store(Tok + pos, (b * B + i // 8).to(tl.int64), mask=m)
    tl.store(W + pos, tl.load(Wt + at, mask=m, other=0.0), mask=m)


def route_all(src, router, bias, scale):
    """src [T, 16, 512] -> per head: tokens [8T] and weights [8T] grouped by expert (stable), and rows per expert [16, 256]."""
    T, H, _ = src.shape
    d, B = src.device, 32
    ids = torch.empty((H, T, 8), dtype=torch.uint8, device=d)
    wt = torch.empty((H, T, 8), device=d)
    _route_k[(triton.cdiv(T, 16), H)](src, router, bias, ids, wt, T, H, float(scale), 16, 64, num_warps=4)
    nb = triton.cdiv(T, B)
    c = torch.empty((H, 256, nb), dtype=torch.int32, device=d)
    _hist_k[(nb, H)](ids, c, T, nb, B, num_warps=4)
    flat = c.view(H, -1)
    off = flat.cumsum(1, dtype=torch.int32).sub_(flat)
    counts = c.sum(2)
    tok = torch.empty((H, T * 8), dtype=torch.int64, device=d)
    w = torch.empty((H, T * 8), device=d)
    _scatter_k[(nb, H)](ids, wt, off, tok, w, T, nb, B, num_warps=4)
    return tok, w, counts


def mix(s, last=None, nxt=None, sizes=None, first=None):
    """last = (branch result, post, res) to add to the streams s, in place. nxt = (proj [kinds, 24, 4D], bias) of the next
    branch, in 32 bits: returns its input x and its (post, res). The weights are rounded to BF16 as in the reference and
    must be right before that, because they multiply the whole state.
    first = (result, post, res) of an earlier branch that is not in s yet. With `last` both are added. Without it s is only
    read: x is what it would be with `first` added, and `first` stays to be added later. That saves writing s once a layer."""
    T, D = len(s), s.shape[1] // 4
    e = torch.empty(0)
    out, post, res = last or (e, e, e)
    out0, post0, res0 = first or (e, e, e)
    proj, bias = nxt or (e, e)
    x = post2 = res2 = e
    if nxt:
        x, post2, res2 = s.new_empty((T, D)), s.new_empty((T, 4)), s.new_empty((T, 16))
    mod, start = cuda("mix"), 0
    name = "mix_peek" if first and not last else ("mix_first_" if first else "mix_") + ("both" if last and nxt else "in" if nxt else "out")
    for kind, n in enumerate(sizes if nxt and len(proj) > 1 else [T]):
        if n:
            at = lambda a: a[start:start + n] if a.numel() else a
            mod(name, -(-n // (8 * MIX_ROWS)), 256, 73728 if nxt else 0, at(out0), at(post0), at(res0), at(s), at(out), at(post), at(res), proj[kind] if nxt else e, bias, at(x), at(post2), at(res2), n, D)
        start += n
    return x, post2, res2


MIX_ROWS = 1  # rows per warp, RW in mix.cu


@triton.jit
def _had(x, R: tl.constexpr):
    """x [R, 256] times the file's orthogonal matrix, (ones - 2 * antidiagonal of size 4) four times over, / 16."""
    y = tl.reshape(x, (R, 4, 64))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 4, 4, 16))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 16, 4, 4))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 64, 4))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    return tl.reshape(y, (R, 256)) * 0.0625


@triton.jit
def _quant_in_k(X, Norm, XQ, SX, V, VA, D: tl.constexpr, NORM: tl.constexpr, KINDS: tl.constexpr):
    """One token: optional RMS norm with learned weights, rotation, INT8 with one scale per token."""
    row = tl.program_id(0).to(tl.int64)
    at = tl.arange(0, 8)[:, None] * 256 + tl.arange(0, 256)[None, :]
    kind = 0
    if KINDS:
        kind = (row >= V).to(tl.int32) + (row >= VA).to(tl.int32)
    xp, wp = X + row * D + at, Norm + kind * D + at
    s, ss = 1e-30, 0.0
    for i in range(0, D, 2048):  # the norm only scales the row, so its largest value is known after one pass
        x = tl.load(xp + i).to(tl.float32)
        if NORM:
            ss += tl.sum(tl.sum(x * x, axis=1), axis=0)
            x *= tl.load(wp + i)
        s = tl.maximum(s, tl.max(tl.max(tl.abs(_had(x, 8)), axis=1), axis=0))
    s = s / 127.0
    inv = 1.0 / s
    for i in range(0, D, 2048):
        x = tl.load(xp + i).to(tl.float32)
        if NORM:
            x *= tl.load(wp + i)
        tl.store(XQ + row * D + i + at, libdevice.rint(_had(x, 8) * inv).to(tl.int8))
    if NORM:
        s = s / tl.sqrt(ss / D + 1e-6)
    tl.store(SX + row, s)


def quant_in(x, norm=None, sizes=None):
    T, D = x.shape
    xq, sx = torch.empty((T, D), dtype=torch.int8, device=x.device), torch.empty(T, device=x.device)
    if T:
        V, VA = (sizes[0], sizes[0] + sizes[1]) if sizes else (0, 0)
        _quant_in_k[(T,)](x, norm if norm is not None else sx, xq, sx, V, VA, D, norm is not None,
                          norm is not None and len(norm) > 1, num_warps=8)
    return xq, sx


@triton.jit
def _quant_blocks_k(X, XQ, SX, D: tl.constexpr, G: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    at = tl.arange(0, 8)[:, None] * 256 + tl.arange(0, 256)[None, :]
    for i in range(0, D, 2048):
        h = _had(tl.load(X + row * D + i + at).to(tl.float32), 8)
        h = tl.reshape(h, (2048 // G, G))
        s = tl.maximum(tl.max(tl.abs(h), axis=1), 1e-30) / 127.0
        tl.store(SX + row * (D // G) + i // G + tl.arange(0, 2048 // G), s)
        tl.store(XQ + row * D + i + tl.reshape(at, (2048 // G, G)), libdevice.rint(h * (1.0 / s)[:, None]).to(tl.int8))


def quant_blocks(x, G=1024):
    """Rotation and INT8 with one scale per token and G features (256 to 2048): for inputs made of heads of very different sizes."""
    T, D = x.shape
    xq, sx = torch.empty((T, D), dtype=torch.int8, device=x.device), torch.empty((T, D // G), device=x.device)
    if T:
        _quant_blocks_k[(T,)](x, xq, sx, D, G, num_warps=8)
    return xq, sx


@triton.jit
def _tile(pid, nr, nc, CN: tl.constexpr):
    """Program number -> row tile, column tile. All rows meet CN column tiles before the next CN: these weights stay in L2."""
    band = pid // (nr * CN)
    width = tl.minimum(nc - band * CN, CN)
    pid = pid - band * nr * CN
    return pid // width, band * CN + pid % width


@triton.jit
def _mm_k(XQ, SX, W, SW, Out, T, N, nr, CN: tl.constexpr, K: tl.constexpr, G: tl.constexpr, ADD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pr, pc = _tile(tl.program_id(0), nr, N // BN, CN)
    r = pr.to(tl.int64) * BM + tl.arange(0, BM)
    c = pc.to(tl.int64) * BN + tl.arange(0, BN)
    k, m = tl.arange(0, BK), r < T
    y = tl.zeros((BM, BN), tl.float32)
    xp, wp = XQ + r[:, None] * K + k[None, :], W + c[None, :] * K + k[:, None]
    for g in range(0, K // G):  # G input features share a scale
        acc = tl.zeros((BM, BN), tl.int32)
        for t in range(0, G, BK):
            acc = tl.dot(tl.load(xp + g * G + t, mask=m[:, None], other=0), tl.load(wp + g * G + t), acc, out_dtype=tl.int32)
        y += acc.to(tl.float32) * tl.load(SX + r * (K // G) + g, mask=m, other=0.0)[:, None]
    y *= tl.load(SW + c)[None, :]
    at = Out + r[:, None] * N + c[None, :]
    if ADD:
        y += tl.load(at, mask=m[:, None], other=0.0).to(tl.float32)
    tl.store(at, y.to(tl.bfloat16), mask=m[:, None])


def mm8(xq, sx, w, sw, out=None, warps=8, stages=3, band=16, bm=128, bn=128, dst=None, bk=64):
    """xq [T, K] INT8 @ w [N, K].T -> BF16 [T, N], added to `out` or written to `dst` or to new memory. sx: [T] or [T, groups]."""
    T, N, add = len(xq), len(w), out is not None
    out = out if add else dst if dst is not None else torch.empty((T, N), dtype=torch.bfloat16, device=xq.device)
    if T:
        nr = triton.cdiv(T, bm)
        _mm_k[(nr * (N // bn),)](xq, sx, w, sw, out, T, N, nr, band, xq.shape[1], xq.shape[1] // (sx.shape[1] if sx.ndim > 1 else 1), add, bm, bn, bk, num_warps=warps, num_stages=stages)
    return out


@triton.jit
def _up_k(XQ, SX, W, SW, Hid, SH, T, nr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """Both halves of a gated projection, SwiGLU, the next matrix's rotation, INT8 with one scale per row and 256 features."""
    H: tl.constexpr = N // 2
    pid = tl.program_id(0)
    r = (pid // (H // 256)).to(tl.int64) * BM + tl.arange(0, BM)
    blk = (pid % (H // 256)).to(tl.int64)
    c, k, m = tl.arange(0, 256), tl.arange(0, BK), r < T
    xp, wp = XQ + r[:, None] * K + k[None, :], W + (blk * 256 + c[None, :]) * K + k[:, None]
    g, u = tl.zeros((BM, 256), tl.int32), tl.zeros((BM, 256), tl.int32)
    for t in range(0, K, BK):
        a = tl.load(xp + t, mask=m[:, None], other=0)
        g = tl.dot(a, tl.load(wp + t), g, out_dtype=tl.int32)
        u = tl.dot(a, tl.load(wp + H * K + t), u, out_dtype=tl.int32)
    sx, sp = tl.load(SX + r, mask=m, other=0.0)[:, None], SW + blk * 256 + c
    gf = tl.minimum(g.to(tl.float32) * sx * tl.load(sp)[None, :], 7.0)
    uf = tl.clamp(u.to(tl.float32) * sx * tl.load(sp + H)[None, :], -7.0, 7.0)
    h = _had(gf * tl.sigmoid(1.702 * gf) * (uf + 1.0), BM)
    s = tl.maximum(tl.max(tl.abs(h), axis=1), 1e-30) / 127.0
    tl.store(SH + r * (H // 256) + blk, s, mask=m)
    tl.store(Hid + r[:, None] * H + blk * 256 + c[None, :], libdevice.rint(h * (1.0 / s)[:, None]).to(tl.int8), mask=m[:, None])


@triton.jit
def _down_k(HA, SA, WA, SWA, HB, SB, WB, SWB, Out, T, N, K: tl.constexpr, TWO: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Sum of one or two INT8 products whose inputs have one scale per row and 256 features."""
    pid, nc = tl.program_id(0), N // BN
    r = (pid // nc).to(tl.int64) * BM + tl.arange(0, BM)
    c = (pid % nc).to(tl.int64) * BN + tl.arange(0, BN)
    k, m = tl.arange(0, BK), r < T
    f, f2 = tl.zeros((BM, BN), tl.float32), tl.zeros((BM, BN), tl.float32)
    for g in range(0, K // 256):
        i = tl.zeros((BM, BN), tl.int32)
        for t in range(0, 256, BK):
            i = tl.dot(tl.load(HA + r[:, None] * K + g * 256 + t + k[None, :], mask=m[:, None], other=0), tl.load(WA + c[None, :] * K + g * 256 + t + k[:, None]), i, out_dtype=tl.int32)
        f += i.to(tl.float32) * tl.load(SA + r * (K // 256) + g, mask=m, other=0.0)[:, None]
    f = f * tl.load(SWA + c)[None, :]
    if TWO:
        for g in range(0, K // 256):
            i = tl.zeros((BM, BN), tl.int32)
            for t in range(0, 256, BK):
                i = tl.dot(tl.load(HB + r[:, None] * K + g * 256 + t + k[None, :], mask=m[:, None], other=0), tl.load(WB + c[None, :] * K + g * 256 + t + k[:, None]), i, out_dtype=tl.int32)
            f2 += i.to(tl.float32) * tl.load(SB + r * (K // 256) + g, mask=m, other=0.0)[:, None]
        f += f2 * tl.load(SWB + c)[None, :]
    tl.store(Out + r[:, None] * N + c[None, :], f.to(tl.bfloat16), mask=m[:, None])


def gated_up(xq, sx, w, sw, warps=8, stages=3, bm=64, bk=64):
    (T, K), N = xq.shape, len(w)
    hid, sh = torch.empty((T, N // 2), dtype=torch.int8, device=xq.device), torch.empty((T, N // 512), device=xq.device)
    nr = triton.cdiv(T, bm)
    _up_k[(nr * (N // 512),)](xq, sx, w, sw, hid, sh, T, nr, N, K, bm, bk, num_warps=warps, num_stages=stages)
    return hid, sh


def down(a, wa, sa, b=None, wb=None, sb=None, out=None, warps=8, stages=3, bm=128, bn=128, bk=64):
    (ha, sha), (hb, shb) = a, b or a
    (T, K), N = ha.shape, len(wa)
    out = out if out is not None else torch.empty((T, N), dtype=torch.bfloat16, device=ha.device)
    _down_k[(triton.cdiv(T, bm) * (N // bn),)](ha, sha, wa, sa, hb, shb, wb if b else wa, sb if b else sa, out, T, N, K, b is not None, bm, bn, bk,
                                               num_warps=warps, num_stages=stages)
    return out


@triton.jit
def _h128(x, R: tl.constexpr):
    """x [R, 128] times an orthogonal +-1 matrix / sqrt(128)."""
    y = tl.reshape(x, (R, 4, 32))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 4, 4, 8))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 16, 4, 2))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 64, 2))
    j = tl.arange(0, 2)
    y = tl.sum(y, axis=1, keep_dims=True) * tl.where(j == 0, 1.0, 0.0)[None, :] + tl.where(j == 1, 1.0, 0.0)[None, :] * (2.0 * tl.sum(tl.where(j[None, :] == 0, y, 0.0), axis=1, keep_dims=True) - tl.sum(y, axis=1, keep_dims=True))
    return tl.reshape(y, (R, 128)) * 0.08838834764831845


@triton.jit
def _quant_k(X, Q, S, T, MODE: tl.constexpr):
    """MODE 0: queries, rotated, one scale per row. 1: keys, rotated, one scale per 128 keys. 2: values, one scale per 128 keys and feature."""
    t, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i, d = tl.arange(0, 128), tl.arange(0, 128)
    m = (t * 128 + i < T)[:, None]
    at = (h * T + t * 128 + i[:, None]) * 128 + d[None, :]
    n = tl.cdiv(T, 128)
    x = tl.load(X + at, mask=m, other=0.0).to(tl.float32)
    if MODE != 2:
        x = _h128(x, 128)
    if MODE == 0:
        s = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30) / 127.0
        tl.store(S + h * n * 128 + t * 128 + i, s)
        x = x * (1.0 / s)[:, None]
    elif MODE == 1:
        s = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-30) / 127.0
        tl.store(S + h * n + t, s)
        x = x * (1.0 / s)
    else:
        s = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-30) / 127.0
        tl.store(S + (h * n + t) * 128 + d, s)
        x = x * (1.0 / s)[None, :]
    tl.store(Q + (h * n * 128 + t * 128 + i[:, None]) * 128 + d[None, :], libdevice.rint(x).to(tl.int8))


def quantise(x, mode):
    H, T, _ = x.shape
    n = triton.cdiv(T, 128)
    q = torch.empty((H, n * 128, 128), dtype=torch.int8, device=x.device)
    s = torch.empty((H, n * (128 if mode != 1 else 1)), device=x.device)
    _quant_k[(n, H)](x, q, s, T, mode, num_warps=8)
    return q, s


@triton.jit
def _pack_k(X, Q, S, SV, T, n, VALUES: tl.constexpr):
    """Keys (rotated, one scale per tile) or values (one scale per feature) as INT8 tiles in the layout attn.cu reads."""
    t, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i, d = tl.arange(0, 128), tl.arange(0, 128)
    x = tl.load(X + (h * T + t * 128 + i[:, None]) * 128 + d[None, :], mask=(t * 128 + i < T)[:, None], other=0.0).to(tl.float32)
    base = Q + (h * n + t) * 16384
    if VALUES:  # row = feature, bytes = keys in the order of the score registers
        x = x * (1.0 / tl.load(SV + h * 128 + d))[None, :]
        j = i >> 3
        s = (j >> 2) * 32 + ((j >> 1) & 1) * 16 + ((i >> 1) & 3) * 4 + (j & 1) * 2 + (i & 1)
        at = d[None, :] * 128 + ((s[:, None] >> 4) ^ (d[None, :] & 7)) * 16 + (s[:, None] & 15)
    else:
        x = _h128(x, 128)
        f = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-30) / 127.0
        tl.store(S + h * n + t, f)
        x = x * (1.0 / f)
        at = i[:, None] * 128 + ((d[None, :] >> 4) ^ (i[:, None] & 7)) * 16 + (d[None, :] & 15)
    tl.store(base + at, libdevice.rint(x).to(tl.int8))


def pack(x, values):
    G, T, _ = x.shape
    n = triton.cdiv(T, 128)
    q = torch.empty((G, n, 128, 128), dtype=torch.int8, device=x.device)
    s = x.abs().amax(1).float().clamp_(min=1e-30).div_(127) if values else torch.empty((G, n), device=x.device)
    _pack_k[(n, G)](x, q, s, s, T, n, values, num_warps=8)
    return q, s


def attend8(packed, sinks, T, gate=None):
    """packed = (q, sq, k, sk, v, sv) in INT8 -> [H, T, 128] BF16, or [T, H*128] times sigmoid(gate [T, H])."""
    H, G = len(packed[0]), len(packed[2])
    out = torch.empty((T, H * 128) if gate is not None else (H, T, 128), dtype=torch.bfloat16, device=sinks.device)
    cuda("attn")("attend", H * triton.cdiv(T, 128), 256, 5 * 16384, *packed, sinks, gate if gate is not None else torch.empty(0), out, T, H, H // G)
    return out


def attention8(q, k, v, sinks, gate=None):
    """q [H, T, 128], k and v [G, T, 128] BF16, sinks [H]."""
    return attend8((*quantise(q, 0), *pack(k, False), *pack(v, True)), sinks, q.shape[1], gate)


@triton.jit
def _qk_k(XQ, SX, W, SW, Norm, Rope, Out, S, T, n, HEADS: tl.constexpr, KEYS: tl.constexpr, K: tl.constexpr, CN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """One head of 128 features for BM tokens: multiply, RMS norm, rotary on the first 96 features (pairs d, d + 48),
    rotation against outliers, INT8. Queries get one scale per token, keys one per 128 tokens, in the layout of attn.cu."""
    pr, h = _tile(tl.program_id(0), tl.cdiv(T, BM), HEADS, CN)
    rows, c = pr.to(tl.int64) * BM + tl.arange(0, BM), tl.arange(0, 128)
    k, m = tl.arange(0, BK), rows < T
    acc = tl.zeros((BM, 128), tl.int32)
    xp, wp = XQ + rows[:, None] * K + k[None, :], W + (h.to(tl.int64) * 128 + c[None, :]) * K + k[:, None]
    for t in range(0, K, BK):
        acc = tl.dot(tl.load(xp + t, mask=m[:, None], other=0), tl.load(wp + t), acc, out_dtype=tl.int32)
    x = acc.to(tl.float32) * tl.load(SX + rows, mask=m, other=0.0)[:, None] * tl.load(SW + h * 128 + c)[None, :]
    x = x * (1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + 1e-6))[:, None] * tl.load(Norm + c)[None, :]
    low, turned = c < 48, c < 96
    p = tl.gather(x, tl.broadcast_to(tl.where(low, c + 48, tl.where(turned, c - 48, c))[None, :], (BM, 128)), 1)
    a = tl.where(low, c, c - 48)
    at = Rope + rows[:, None] * 96 + a[None, :]
    sin = tl.load(at, mask=m[:, None] & turned[None, :], other=0.0)
    cos = tl.load(at + 48, mask=m[:, None] & turned[None, :], other=1.0)
    x = _h128(x * cos + p * tl.where(low[None, :], -sin, sin), BM)
    x = tl.where(m[:, None], x, 0.0)
    if KEYS:
        if KEYS == 2:       # one scale for all keys, given
            s = tl.load(S + h)
            x = tl.minimum(tl.maximum(x, -127.0 * s), 127.0 * s)
        else:
            s = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-30) / 127.0
            tl.store(S + h * n + pr, s)
        i = tl.arange(0, BM)
        o = Out + (h.to(tl.int64) * n + pr) * 16384 + i[:, None] * 128 + ((c[None, :] >> 4) ^ (i[:, None] & 7)) * 16 + (c[None, :] & 15)
        tl.store(o, libdevice.rint(x * (1.0 / s)).to(tl.int8))
    else:
        s = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30) / 127.0
        inside = rows < n * 128
        tl.store(S + h.to(tl.int64) * n * 128 + rows, s, mask=inside)
        tl.store(Out + (h.to(tl.int64) * n * 128 + rows[:, None]) * 128 + c[None, :], libdevice.rint(x * (1.0 / s)[:, None]).to(tl.int8), mask=inside[:, None])


@triton.jit
def _gates_k(X, P, G, T, D: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """x [T, D] BF16, normalised, times 64 rows of P in 32 bits. P already holds the norm's learned weights."""
    rows, g, k = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM), tl.arange(0, 64), tl.arange(0, BK)
    m = rows < T
    acc, ss = tl.zeros((BM, 64), tl.float32), tl.zeros((BM,), tl.float32)
    for t in range(0, D, BK):
        x = tl.load(X + rows[:, None] * D + t + k[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=1)
        acc = tl.dot(x, tl.load(P + g[None, :] * D + t + k[:, None]), acc, input_precision="ieee")
    tl.store(G + rows[:, None] * 64 + g[None, :], acc * (1.0 / tl.sqrt(ss / D + 1e-6))[:, None], mask=m[:, None])


def gates(x, p, out):
    """Logits of the 64 output gates of attention. p = linear_g * norm weights."""
    if len(x):
        _gates_k[(triton.cdiv(len(x), 32),)](x, p, out, len(x), x.shape[1], 32, 64, num_warps=4)
    return out


def qkv8(xq, sx, w, sw, q_norm, k_norm, rope, warps=8, stages=3, bm=256):
    """Quantised queries, keys and values straight from the quantised input: what attn.cu takes."""
    (T, K), d = xq.shape, xq.device
    n, nr = triton.cdiv(T, 128), triton.cdiv(T, bm)
    q, sq = torch.empty((64, n * 128, 128), dtype=torch.int8, device=d), torch.empty((64, n * 128), device=d)
    k, sk = torch.empty((8, n, 128, 128), dtype=torch.int8, device=d), torch.empty((8, n), device=d)
    _qk_k[(nr * 64,)](xq, sx, w, sw, q_norm, rope, q, sq, T, n, 64, False, K, 16, bm, 64, num_warps=warps, num_stages=stages)
    _qk_k[(n * 8,)](xq, sx, w[8192:], sw[8192:], k_norm, rope, k, sk, T, n, 8, True, K, 8, 128, 64, num_warps=8, num_stages=stages)
    v = mm8(xq, sx, w[9216:], sw[9216:]).view(T, 8, 128).transpose(0, 1).contiguous()
    return q, sq, k, sk, *pack(v, True)


@triton.jit
def _qk(X, W, Rope, Y, T, stride, G: tl.constexpr, D: tl.constexpr, OFF: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    g, d = tl.arange(0, G), tl.arange(0, D)
    half = R // 2
    low, turned = d < half, d < R  # features [0, R) turn in pairs (d, d + R/2), the others stay
    partner = tl.where(low, d + half, tl.where(turned, d - half, d))
    base = X + row * stride + OFF + g[:, None] * D
    v = tl.load(base + d[None, :]).to(tl.float32)
    p = tl.load(base + partner[None, :]).to(tl.float32)
    r = 1.0 / tl.sqrt(tl.sum(v * v, axis=1) / D + 1e-6)
    v = v * r[:, None] * tl.load(W + d)[None, :]
    p = p * r[:, None] * tl.load(W + partner)[None, :]
    angle = tl.where(low, d, d - half)
    sin = tl.load(Rope + row * R + angle, mask=turned, other=0.0)
    cos = tl.load(Rope + row * R + half + angle, mask=turned, other=1.0)
    out = v * cos[None, :] + p * tl.where(low, -sin, sin)[None, :]
    tl.store(Y + g[:, None].to(tl.int64) * T * D + row * D + d[None, :], out.to(tl.bfloat16))


def norm_rope(raw, offset, heads, w, rope, out, start):
    """Heads [offset, offset + heads*128) of raw [n, stride]: normalise, rotate by position, write to out [heads, T, 128].
    rope [T, 96] holds sines, then cosines: only the first 96 features of a head turn."""
    if len(raw):
        T = out.shape[1]
        _qk[(len(raw),)](raw, w, rope[start:start + len(raw)], out[:, start:], T, raw.shape[1], heads, 128, offset, rope.shape[1],
                         num_warps=8 if heads > 8 else 4)

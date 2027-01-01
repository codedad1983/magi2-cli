"""ConvRot kernels for SM89 and runtime-checked SM120. Packed W4 tensors stay compressed in the reader."""
import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

import torch

from .grouped import triton, _h16

if triton is not None:
    import triton.language as tl

log = logging.getLogger(__name__)
_FEATURES = frozenset(("dense FP8", "MoE FP8", "QK-RoPE"))
_DISABLED = set()
_ACTIVE = set()
_COUNTS = ContextVar("convrot_counts", default=None)


@lru_cache(maxsize=8)
def _arch(device):
    if device.type == "cuda" and not torch.version.hip:
        return torch.cuda.get_device_capability(device)
    return None


def _label(device):
    return "SM%d%d" % _arch(device)


def _probe_sm120(device):
    """Keep compiler crashes and CUDA errors during first-use checks out of ComfyUI."""
    if getattr(sys, "frozen", False) or not sys.executable:
        raise RuntimeError("no standalone Python interpreter")
    if sys.platform == "win32":
        installed = set()
        for package in ("triton", "triton-windows"):
            try:
                installed.add((package, metadata.version(package)))
            except metadata.PackageNotFoundError:
                pass
        if len(installed) > 1:
            raise RuntimeError("both triton and triton-windows installed, check your Python environment")
    script = Path(__file__).resolve().parents[1] / "check_convrot.py"
    # Follow the host's site policy so user-installed wheels remain visible in
    # a normal venv, without re-enabling them in an isolated portable build.
    flags = ["-I"] if sys.flags.isolated else (["-s"] if sys.flags.no_user_site else [])
    cmd = [sys.executable, *flags, "-B", "-X", "utf8", str(script), "--device", str(device.index)]
    log.info("[WF-MAGI2] SM120 checking ConvRot on %s in a separate process", device)
    child = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=120,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if child.returncode:
        last = child.stderr.decode("utf-8", errors="replace").strip().splitlines()
        detail = f" ({last[-1][:160]})" if last else ""
        raise RuntimeError(f"check_convrot.py exited with code {child.returncode}{detail}")
    result = json.loads(child.stdout.splitlines()[-1])
    if (result["arch"] != [12, 0] or result["device"] != device.index
            or result["torch"] != str(torch.__version__) or result["triton"] != triton.__version__):
        raise RuntimeError("device or runtime mismatch")
    passed, failed = result["passed"], result["failed"]
    if (not isinstance(passed, dict) or not isinstance(failed, dict)
            or passed.keys() & failed.keys() or passed.keys() | failed.keys() != _FEATURES):
        raise RuntimeError("incomplete check_convrot.py result")
    for name, reason in failed.items():
        log.warning("[WF-MAGI2] SM120 %s check failed (%s), using original path", name, reason)
    log.info("[WF-MAGI2] SM120 ConvRot checks passed: %s", ", ".join(passed) or "none")
    return frozenset(passed)


@lru_cache(maxsize=8)
def _supported(device):
    if triton is None or not hasattr(torch, "float8_e4m3fn") or not hasattr(tl, "float8e4nv"):
        return frozenset()
    arch = _arch(device)
    if arch == (8, 9):
        return _FEATURES
    if arch == (12, 0):
        try:
            return _probe_sm120(device)
        except Exception as exc:
            log.warning("[WF-MAGI2] SM120 ConvRot check unavailable (%s), keeping original path", exc)
    return frozenset()


def prepare(device):
    if os.getenv("WF_MAGI2_ADA_FP8", "1") == "0":
        return frozenset()
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _supported(device)


def enabled(device, feature):
    return feature in prepare(device) and (device, feature) not in _DISABLED


@contextmanager
def step_counts(device):
    """Count successful tiles per sampling step without synchronizing the GPU."""
    counts = {}
    token = _COUNTS.set(counts)
    try:
        yield
    finally:
        _COUNTS.reset(token)
    if counts:
        log.info("[WF-MAGI2] %s ConvRot tiles | dense FP8 %d | MoE FP8 %d | QK-RoPE %d",
                 _label(device), counts.get("dense FP8", 0), counts.get("MoE FP8", 0), counts.get("QK-RoPE", 0))


def _active(device, feature):
    counts = _COUNTS.get()
    if counts is not None:
        counts[feature] = counts.get(feature, 0) + 1
    key = device, feature
    if key not in _ACTIVE:
        _ACTIVE.add(key)
        log.info("[WF-MAGI2] %s %s active", _label(device), feature)


def _disable(device, feature, exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        raise exc
    _DISABLED.add((device, feature))
    log.warning("[WF-MAGI2] %s %s unavailable, using original path: %s", _label(device), feature, exc)


if triton is not None:
    @triton.jit
    def _qk_kernel(Raw, WQ, WK, Rope, Positions, Q, K, V, row_stride, start,
                   EPS: tl.constexpr, H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   R: tl.constexpr, BLOCK: tl.constexpr, PERM: tl.constexpr):
        # Each CTA owns BLOCK heads of one row. Neither the QKV slice nor the
        # reordered, normalized FP32 intermediate is materialized.
        row = tl.program_id(0)
        group = tl.program_id(1)
        if PERM:
            pos = tl.load(Positions + start + row).to(tl.int64)
        else:
            pos = (start + row).to(tl.int64)
        # MAGI-2 normalizes the entire 128-d head. Only the first 96
        # channels (48 pairs) use rotary embeddings. Load the remaining
        # channels as two 16-wide stripes and pass them through unchanged.
        cols = tl.arange(0, D // 2)
        spin = cols < R // 2
        c0 = tl.where(spin, cols, cols + R // 2)
        c1 = tl.where(spin, cols + R // 2, cols + D // 2)
        head = group * BLOCK + tl.arange(0, BLOCK)
        offset = row * row_stride + head[:, None] * D
        a = tl.load(Raw + offset + c0[None, :]).to(tl.float32)
        b = tl.load(Raw + offset + c1[None, :]).to(tl.float32)
        norm = tl.rsqrt(tl.sum(a * a + b * b, axis=1) * (1.0 / D) + EPS)
        sn = tl.load(Rope + pos * R + cols, spin, 0.).to(tl.float32)
        cs = tl.load(Rope + pos * R + R // 2 + cols, spin, 1.).to(tl.float32)
        if group < H // BLOCK:
            u = a * norm[:, None] * tl.load(WQ + c0)[None, :]
            v = b * norm[:, None] * tl.load(WQ + c1)[None, :]
            dst = (pos * H + head[:, None]) * D
            tl.store(Q + dst + c0[None, :], u * cs[None, :] - v * sn[None, :])
            tl.store(Q + dst + c1[None, :], v * cs[None, :] + u * sn[None, :])
        else:
            u = a * norm[:, None] * tl.load(WK + c0)[None, :]
            v = b * norm[:, None] * tl.load(WK + c1)[None, :]
            dst = (pos * G + head[:, None] - H) * D
            tl.store(K + dst + c0[None, :], u * cs[None, :] - v * sn[None, :])
            tl.store(K + dst + c1[None, :], v * cs[None, :] + u * sn[None, :])
            tl.store(V + dst + cols[None, :], tl.load(Raw + offset + G * D + cols[None, :]))
            tl.store(V + dst + D // 2 + cols[None, :],
                     tl.load(Raw + offset + G * D + D // 2 + cols[None, :]))

    @triton.jit
    def _expand_four(q):
        # PRMT uses each nibble as a selector. A set sign bit replicates
        # the table entry's MSB (always zero). The negative table stores
        # half the byte pattern, so the final multiply restores the sign.
        return tl.inline_asm_elementwise(
            asm="""{
                .reg .b32 p, n, inv;
                prmt.b32 p, 0x44403800, 0x4e4c4a48, $1;
                xor.b32 inv, $1, 0x8888;
                prmt.b32 n, 0x65666768, 0x5c606264, inv;
                mad.lo.u32 $0, n, 2, p;
            }""",
            constraints="=r,r", args=[q.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1)

    @triton.jit
    def _int4_codes(q):
        w = _expand_four(q)
        even = tl.interleave(w.to(tl.uint8), (w >> 16).to(tl.uint8))
        odd = tl.interleave((w >> 8).to(tl.uint8), (w >> 24).to(tl.uint8))
        return tl.interleave(even, odd).to(tl.float8e4nv, bitcast=True)

    @triton.jit
    def _expand_kernel(Q, Out, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(Out + offsets, _expand_four(tl.load(Q + offsets)))

    @triton.jit
    def _e4m3(x):
        # Lower in pairs even on Triton versions using scalar emulation for sm89.
        return tl.inline_asm_elementwise(
            asm="""{
                .reg .b16 lo, hi;
                cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;
                cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;
                mov.b32 $0, {lo, hi};
            }""",
            constraints="=r,f,f,f,f", args=[x], dtype=tl.uint8,
            is_pure=True, pack=4).to(tl.float8e4nv, bitcast=True)

    @triton.jit
    def _quant_kernel(X, Out, S, M, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        x = tl.load(X + row * K + j, mask=(row < M) & (j < K), other=0.).to(tl.float32)
        step = tl.maximum(tl.max(tl.abs(x), axis=0), 1.e-12) * (1.0 / 448.0)
        tl.store(Out + row * K + j, _e4m3(x / step), mask=j < K)
        tl.store(S + row, tl.where(row < M, step, 0.))

    @triton.jit
    def _rescale_kernel(Y, SX, SW, Out, N: tl.constexpr, ADD: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        w = tl.load(SW + (i % N))
        x = tl.load(SX + (i // N))
        value = tl.load(Y + i).to(tl.float32) * (w * x)
        if ADD:
            value = value.to(tl.bfloat16).to(tl.float32) + tl.load(Out + i).to(tl.float32)
        tl.store(Out + i, value)

    @triton.jit
    def _rotate_kernel(X, H16, Out, S, stride, WIDTH: tl.constexpr, SWIGLU: tl.constexpr):
        # H256 = H16 (x) H16. Each 512-wide input row consists of two
        # independent rotations; each activated down input uses blocks of 256.
        pid = tl.program_id(0)
        row = pid // (WIDTH // 256) if SWIGLU else pid
        size: tl.constexpr = 256 if SWIGLU else 512
        height: tl.constexpr = size // 16
        local = tl.arange(0, height)[:, None] * 16 + tl.arange(0, 16)[None, :]
        h = tl.load(H16 + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
        if SWIGLU:
            offset = row * stride + (pid % (WIDTH // 256)) * 256 + local
            gate = tl.minimum(tl.load(X + offset).to(tl.float32), 7.0)
            up = tl.clamp(tl.load(X + offset + WIDTH).to(tl.float32), -7., 7.)
            x = (gate * tl.sigmoid(1.702 * gate) * (up + 1.)).to(tl.bfloat16).to(tl.float32)
        else:
            x = tl.load(X + row * stride + local).to(tl.float32)
        mid = tl.dot(x, h, input_precision="tf32")
        mid = tl.permute(tl.reshape(mid, (size // 256, 16, 16)), (0, 2, 1))
        rot = tl.dot(tl.reshape(mid, (height, 16)), h, input_precision="tf32")
        rot = tl.permute(tl.reshape(rot, (size // 256, 16, 16)), (0, 2, 1))
        values = tl.reshape(rot, (size,))
        scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.e-12) * (1.0 / 448.0)
        tl.store(Out + pid * size + tl.arange(0, size), _e4m3(values / scale))
        tl.store(S + pid, scale)

    @triton.jit
    def _grouped_kernel(X, SX, Q, SW, Tiles, Ids, Routes, Out,
                        N: tl.constexpr, K: tl.constexpr, DOWN: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // (N // BN)
        col = pid % (N // BN) * BN + tl.arange(0, BN)
        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2)
        row = start + tl.arange(0, BM)
        valid = row < end
        token = tl.load(Ids + row, valid, 0).to(tl.int32)
        weight = Q + (expert * N + col[:, None]) * (K // 4)
        kk = tl.arange(0, BK)
        pk = tl.arange(0, BK // 4)
        acc = tl.zeros((BM, BN), tl.float32)
        if DOWN:
            for block in range(0, K // 256):
                partial = tl.zeros((BM, BN), tl.float32)
                for k in tl.static_range(0, 256, BK):
                    j = block * 256 + k
                    a = tl.load(X + row[:, None] * K + j + kk[None, :], valid[:, None], 0.)
                    b = tl.load(weight + j // 4 + pk[None, :])
                    partial = tl.dot(a, tl.trans(_int4_codes(b)), partial)
                sx = tl.load(SX + row * (K // 256) + block, valid, 0.)
                acc += partial * sx[:, None]
            route = tl.load(Routes + row, valid, 0.)
            sw = tl.load(SW + expert * N + col)
            projected = (acc * sw[None, :]).to(tl.bfloat16)
            weighted = projected.to(tl.float32) * route[:, None]
            tl.atomic_add(Out + token[:, None] * N + col[None, :], weighted, valid[:, None], sem="relaxed")
        else:
            for k in range(0, K, BK):
                a = tl.load(X + token[:, None] * K + k + kk[None, :])
                b = tl.load(weight + k // 4 + pk[None, :])
                acc = tl.dot(a, tl.trans(_int4_codes(b)), acc)
            sx = tl.load(SX + token)
            sw = tl.load(SW + expert * N + col)
            tl.store(Out + row[:, None] * N + col[None, :], acc * sx[:, None] * sw[None, :], valid[:, None])


def fast_qk_norm_rope(raw, a, kind, rope, positions, start, q, k, v):
    """Write directly to the final sequence-ordered Q, K, V buffers."""
    h, g, d = a.num_heads_q, a.num_heads_kv, a.head_dim
    if (a.linear_qkv.matrix.fmt != "convrot_w4a4" or not enabled(raw.device, "QK-RoPE")
            or raw.dtype != torch.bfloat16 or d != 128 or h % 8 or g % 8
            or raw.stride(-1) != 1 or a.q_norm.eps != a.k_norm.eps
            or rope.ndim != 2 or rope.shape[0] != len(q) or rope.shape[1] not in (96, 128)
            or not rope.is_contiguous() or not q.is_contiguous() or not k.is_contiguous()
            or not v.is_contiguous() or raw.shape[1] != (h + 2 * g) * d
            or (positions is not None and not positions.is_contiguous())):
        return False
    qw = a.q_norm.weight.view(-1, d)[kind if a.q_norm.num_modality > 1 else 0]
    kw = a.k_norm.weight.view(-1, d)[kind if a.k_norm.num_modality > 1 else 0]
    try:
        with torch.cuda.device(raw.device):
            _qk_kernel[(len(raw), (h + g) // 8)](
                raw, qw, kw, rope, positions, q, k, v, raw.stride(0), start,
                a.q_norm.eps, h, g, d, rope.shape[1], 8, positions is not None, num_warps=4)
    except Exception as exc:
        _disable(raw.device, "QK-RoPE", exc)
        return False
    _active(raw.device, "QK-RoPE")
    return True


@lru_cache(maxsize=8)
def _unit(device):
    return torch.ones(1, device=device, dtype=torch.float32)


class Dense:
    """A transient projection. Rebuild in bounded chunks only on fallback."""

    def __init__(self, codes, scale, matrix, start, end):
        self.codes, self.scale = codes, scale
        self.matrix, self.start, self.end = matrix, start, end
        self.original = None

    def materialize(self, device):
        if self.original is None:
            self.codes = self.scale = None
            self.original = self.matrix.materialize(self.start, self.end, device)
        return self.original


def dense_weight(matrix, start, end, device):
    if (matrix.fmt != "convrot_w4a4" or not enabled(device, "dense FP8")
            or not hasattr(torch, "_scaled_mm") or (end - start) % 512
            or matrix.shape[-1] % 256):
        return None
    packed, scale = matrix.read(start, end)
    n, half = packed.shape
    if (packed.dtype != torch.int8 or scale.dtype != torch.float32
            or scale.numel() != n or not packed.is_contiguous() or not scale.is_contiguous()):
        return None
    try:
        with torch.cuda.device(device):
            codes = torch.empty((n, 2 * half), dtype=torch.float8_e4m3fn, device=device)
            # Limit device scratch while reading the 32768 x 6144 gate/up matrix.
            step = max(1, (32 * 1024**2) // (128 * half)) * 128
            for i in range(0, n, step):
                tile = packed[i:i+step].to(device)
                _expand_kernel[(tile.numel() // 1024,)](tile.view(torch.int16), codes[i:i+step].view(torch.int32), 512)
                del tile
            return Dense(codes, scale.to(device).view(-1), matrix, start, end)
    except Exception as exc:
        _disable(device, "dense FP8", exc)
        return None


def _scaled_linear(x, w, out, add):
    m, k = x.shape
    n = w.codes.shape[0]
    padded = (m + 15) // 16 * 16
    a = torch.empty((padded, k), dtype=w.codes.dtype, device=x.device)
    sx = torch.empty(padded, dtype=torch.float32, device=x.device)
    _quant_kernel[(padded,)](x, a, sx, m, k, triton.next_power_of_2(k), num_warps=8)
    # Ada cuBLASLt accepts tensorwise scales. Restore the row and output
    # channel scales in one pass instead of expanding the FP8 operands.
    one = _unit(x.device)
    y = torch._scaled_mm(a, w.codes.T, scale_a=one, scale_b=one,
                         out_dtype=torch.bfloat16, use_fast_accum=False)
    if out is None:
        out = y[:m]
    _rescale_kernel[(m * n // 512,)](y, sx, w.scale, out, n, add, 512, num_warps=4)
    return out


def linear(x, weight, out=None, *, add=False):
    if isinstance(weight, Dense):
        if (weight.codes is not None and enabled(x.device, "dense FP8")
                and x.is_contiguous() and x.dtype == torch.bfloat16
                and (out is None or out.is_contiguous()) and len(x)):
            try:
                with torch.cuda.device(x.device):
                    y = _scaled_linear(x, weight, out, add)
                _active(x.device, "dense FP8")
                return y
            except Exception as exc:
                _disable(x.device, "dense FP8", exc)
        weight = weight.materialize(x.device)
    if add:
        return out.add_(torch.mm(x, weight.T))
    if out is not None:
        return torch.mm(x, weight.T, out=out)
    return torch.nn.functional.linear(x, weight)


class FP8Head(NamedTuple):
    values: torch.Tensor
    scale: torch.Tensor
    raw: torch.Tensor


def can_group(src, gate, down, fast):
    return (fast and gate.fmt == down.fmt == "convrot_w4a4" and src.dtype == torch.bfloat16
            and src.stride(-1) == 1 and src.shape[-1] == 512
            and gate.shape[1:] == (4096, 512) and down.shape[1:] == (512, 2048)
            and enabled(src.device, "MoE FP8"))


def rotate_fp8_rows(head):
    if not enabled(head.device, "MoE FP8"):
        return None
    try:
        with torch.cuda.device(head.device):
            data = head.new_empty(head.shape, dtype=torch.float8_e4m3fn)
            sx = head.new_empty((len(head),), dtype=torch.float32)
            _rotate_kernel[(len(head),)](head, _h16(head.device), data, sx,
                                         head.stride(0), 512, False, num_warps=1)
            return FP8Head(data, sx, head)
    except Exception as exc:
        _disable(head.device, "MoE FP8", exc)
        return None


def swiglu7_rotate_fp8(pair):
    width = pair.shape[1] // 2
    data = pair.new_empty((len(pair), width), dtype=torch.float8_e4m3fn)
    sx = pair.new_empty((len(pair), width // 256), dtype=torch.float32)
    _rotate_kernel[(sx.numel(),)](pair, _h16(pair.device), data, sx, pair.stride(0),
                                  width, True, num_warps=1)
    return data, sx


def _grouped_fp8(x, sx, params, groups, ids, routes, out, down):
    q, sw = params
    _, n, half = q.shape
    tab = groups.device_table(x.device)
    bm, bn, bk = groups.bm, 64 if down else 128, 128
    _grouped_kernel[(len(tab) * (n // bn),)](
        x, sx, q.view(torch.int16), sw, tab, ids, routes, out, n, half * 2, down,
        bm, bn, bk, num_warps=4, num_stages=2)


def expert_chunk(head, gate, down, groups, ids, routes, acc):
    device = acc.device
    if not enabled(device, "MoE FP8"):
        return False
    if not all(q.dtype == torch.int8 and scale.dtype == torch.float32
               and q.is_contiguous() and scale.is_contiguous() and scale.numel() == q.shape[0] * q.shape[1]
               for q, scale in (gate, down)):
        return False
    try:
        with torch.cuda.device(device):
            pair = head.raw.new_empty((groups.rows, gate[0].shape[1]))
            _grouped_fp8(head.values, head.scale, gate, groups, ids, routes, pair, False)
            data, sx = swiglu7_rotate_fp8(pair)
            del pair
            _grouped_fp8(data, sx, down, groups, ids, routes, acc, True)
    except Exception as exc:
        _disable(device, "MoE FP8", exc)
        return False
    _active(device, "MoE FP8")
    return True

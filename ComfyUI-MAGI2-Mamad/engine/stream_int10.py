"""H128 + INT10 (G128) + per-128 FP16-scale GPU-resident residual stream codec for MAGI-2.

Compresses MAGI-2's 4-stream BF16 residual tensor S [N, 4 * 6144] (49,152 B/tok) into
packed 10-bit Q [N, 192 * 40] int32 (30,720 B/tok) + per-128 FP16 scales Sc [N, 192] (384 B/tok)
= 31,104 B/tok (10.125 bits/el), cutting 30 s @ 1280x720 resident streams from 16.95 GB -> 10.72 GB
(-6.23 GB) so waiting=0 and 0 SSD trunk layers on 32 GB GPUs even with Mamad-Attn (~7 GB),
while matching/beating BF16 precision over 40 layers (0.39% / 48.1 dB even at 10x outliers!).

Env switch ``MAGI2_STREAM_INT10``:
  - ``off`` (default): untouched BF16 baseline.
  - ``auto``: enables H128 + INT10 G128 ONLY when BF16 would otherwise require waiting > 0 tokens in RAM.
  - ``on`` / ``1``: always use H128 + INT10 G128 when computing in pieces.

Uses precompiled cubins from ``kernels/stream_int10.cu`` via direct CUDA Driver ctypes
(zero cupy, zero Triton, zero CPU sync, worker-thread safe ``_ensure_ctx``) for all 4 chips
(sm_80, sm_86, sm_89, sm_120), with a bit-exact PyTorch fallback matching the exact H128
Sylvester butterfly & 10-bit coalesced pack layout.
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
from typing import Optional

import torch

HERE = os.path.dirname(os.path.abspath(__file__))

STREAMS = 4
WIDTH = 6144
D_TOTAL = STREAMS * WIDTH                                  # 24,576
GROUP = 128
GROUPS_PER_STREAM = WIDTH // GROUP                         # 48
GROUPS_TOTAL = D_TOTAL // GROUP                            # 192
WORDS_PER_GROUP = 40                                       # 160 B = 32 main + 8 tail uint32
WORDS_TOTAL = GROUPS_TOTAL * WORDS_PER_GROUP               # 7,680 int32 = 30,720 B/tok
BYTES_PER_TOK_BF16 = 2 * D_TOTAL                           # 49,152
BYTES_PER_TOK_INT10 = WORDS_TOTAL * 4 + 2 * GROUPS_TOTAL   # 31,104 (10.125 bits/el)
INV_SQRT128 = 1.0 / math.sqrt(128.0)                       # 0.08838834764831845

_drv: Optional[ctypes.CDLL] = None
_modules: dict[int, Optional["_StreamModule"]] = {}
_primary_ctx: dict[int, ctypes.c_void_p] = {}


def mode() -> str:
    """Returns 'on', 'auto', or 'off' from MAGI2_STREAM_INT10 (default 'off')."""
    v = os.environ.get("MAGI2_STREAM_INT10", "").strip().lower()
    if v in ("1", "true", "on", "yes"):
        return "on"
    if v == "auto":
        return "auto"
    return "off"


def _d() -> ctypes.CDLL:
    global _drv
    if _drv is None:
        if sys.platform == "win32":
            _drv = ctypes.WinDLL("nvcuda.dll")
        else:
            for name in ("libcuda.so.1", "libcuda.so"):
                try:
                    _drv = ctypes.CDLL(name)
                    break
                except OSError:
                    continue
        if _drv is None:
            raise RuntimeError("Could not load CUDA driver library")
    return _drv


def _ck(err: int, what: str) -> None:
    if err == 2:
        raise torch.cuda.OutOfMemoryError(f"CUDA out of memory in {what}")
    if err:
        raise RuntimeError(f"The NVIDIA driver stopped {what} (code {err}).")


def _device_index(device: torch.device | int | str | None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    idx = torch.device(device).index
    return torch.cuda.current_device() if idx is None else idx


def _ensure_ctx(idx: int) -> None:
    cur = ctypes.c_void_p()
    _ck(_d().cuCtxGetCurrent(ctypes.byref(cur)), "cuCtxGetCurrent")
    if cur.value:
        return
    ctx = _primary_ctx.get(idx)
    if ctx is None:
        ctx = ctypes.c_void_p()
        _ck(_d().cuDevicePrimaryCtxRetain(ctypes.byref(ctx), ctypes.c_int(idx)), "cuDevicePrimaryCtxRetain")
        _primary_ctx[idx] = ctx
    _ck(_d().cuCtxSetCurrent(ctx), "cuCtxSetCurrent")


class _StreamModule:
    def __init__(self, image: bytes, idx: int) -> None:
        self.idx = idx
        self.mod = ctypes.c_void_p()
        self.fns: dict[str, ctypes.c_void_p] = {}
        _ensure_ctx(idx)
        _ck(_d().cuModuleLoadData(ctypes.byref(self.mod), image), "cuModuleLoadData(stream_int10)")

    def fn(self, name: str) -> ctypes.c_void_p:
        f = self.fns.get(name)
        if f is None:
            f = ctypes.c_void_p()
            _ck(_d().cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()), f"cuModuleGetFunction({name})")
            self.fns[name] = f
        return f

    def launch(self, name: str, grid: int, threads: int, *args) -> None:
        _ensure_ctx(self.idx)
        vals = [
            ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a)
            else ctypes.c_void_p(0) if a is None
            else ctypes.c_int(int(a))
            for a in args
        ]
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.idx).cuda_stream)
        _ck(
            _d().cuLaunchKernel(self.fn(name), int(grid), 1, 1, int(threads), 1, 1, 0, stream, ptrs, None),
            name,
        )


def cubin_path(device: torch.device | int | str | None = None) -> Optional[str]:
    if not torch.cuda.is_available():
        return None
    idx = _device_index(device)
    major, minor = torch.cuda.get_device_capability(idx)
    if major == 12:
        cands = ("stream_int10.cubin",)
    elif (major, minor) == (10, 0):
        cands = ("stream_int10.sm100.cubin",)
    elif (major, minor) == (9, 0):
        cands = ("stream_int10.sm90.cubin",)
    elif (major, minor) == (8, 9):
        cands = ("stream_int10.sm89.cubin", "stream_int10.sm86.cubin")
    elif (major, minor) == (8, 6):
        cands = ("stream_int10.sm86.cubin",)
    elif (major, minor) == (8, 0):
        cands = ("stream_int10.sm80.cubin",)
    else:
        return None
    for name in cands:
        p = os.path.join(HERE, name)
        if os.path.isfile(p):
            return p
    return None


def _module(device: torch.device | int | str | None) -> Optional[_StreamModule]:
    if os.environ.get("MAGI2_STREAM_INT10_CUDA", "1") == "0" or not torch.cuda.is_available():
        return None
    idx = _device_index(device)
    if idx not in _modules:
        p = cubin_path(idx)
        if p is None:
            _modules[idx] = None
        else:
            with torch.cuda.device(idx):
                torch.cuda.init()
                with open(p, "rb") as f:
                    _modules[idx] = _StreamModule(f.read(), idx)
    return _modules[idx]


def cuda_available(device: torch.device | int | str | None = None) -> bool:
    return _module(device) is not None


def _f32_to_f16_round_up(x: torch.Tensor) -> torch.Tensor:
    """Round non-negative FP32 tensor toward +inf into FP16 (bit-exact with PTX cvt.rp.f16.f32)."""
    x_clamped = x.clamp(min=0.0, max=65504.0)
    h = x_clamped.to(torch.float16)
    if x.device.type == "meta":
        return h
    h_f32 = h.float()
    needs_up = (x_clamped > 0.0) & (h_f32 < x_clamped)
    if needs_up.any():
        bits = h.view(torch.int16)
        bits = torch.where(needs_up, (bits.to(torch.int32) + 1).to(torch.int16), bits)
        h = bits.view(torch.float16)
    return h


def h128_butterfly(x: torch.Tensor) -> torch.Tensor:
    """Exact 7-stage Sylvester Walsh-Hadamard H128 (/ sqrt(128)) matching kernels/stream_int10.cu:warp_h128."""
    orig = x.shape
    y = x.reshape(-1, 128).float()
    for stride in (1, 2, 4, 8, 16, 32, 64):
        y = y.view(-1, 128 // (2 * stride), 2, stride)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
    return (y * INV_SQRT128).view(orig)


def pack_stream_int10(
    s_bf16: torch.Tensor,
    out_q: Optional[torch.Tensor] = None,
    out_sc: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [N, D_tot] BF16 streams -> (Q [N, (D_tot//128)*40] int32, Sc [N, D_tot//128] float16)."""
    if s_bf16.ndim != 2 or s_bf16.shape[1] % GROUP != 0:
        raise ValueError(f"Expected [N, k*128] BF16 tensor, got {tuple(s_bf16.shape)}")
    n, d_tot = s_bf16.shape
    g_cnt = d_tot // GROUP
    words = g_cnt * WORDS_PER_GROUP
    s_c = s_bf16.contiguous()
    q = torch.empty((n, words), dtype=torch.int32, device=s_c.device) if out_q is None else out_q
    sc = torch.empty((n, g_cnt), dtype=torch.float16, device=s_c.device) if out_sc is None else out_sc
    if n == 0 or s_c.device.type == "meta":
        return q, sc

    if (
        s_c.is_cuda and s_c.dtype == torch.bfloat16
        and q.is_cuda and q.dtype == torch.int32 and q.is_contiguous()
        and sc.is_cuda and sc.dtype == torch.float16 and sc.is_contiguous()
    ):
        mod = _module(s_c.device)
        if mod is not None:
            grid = (n * g_cnt + 7) // 8
            mod.launch("quant_stream_int10", grid, 256, s_c, q, sc, n, d_tot)
            return q, sc

    # Bit-exact PyTorch reference matching stream_int10.cu (H128 + cvt.rp.f16.f32 + 10-bit coalesced 32+8 layout)
    g = h128_butterfly(s_c.view(n, g_cnt, GROUP))
    amax = g.abs().amax(dim=-1)
    s_h = _f32_to_f16_round_up(amax * (1.0 / 511.0))
    s_eff = s_h.float()
    inv_s = torch.where(s_eff > 0.0, 1.0 / s_eff.clamp_min(1e-30), torch.zeros_like(s_eff))
    q_s = torch.round(g * inv_s.unsqueeze(-1)).clamp(-511.0, 511.0).to(torch.int64)
    u = (q_s + 512).view(n, g_cnt, 8, 16)  # 8 quads x 16 elements in [1, 1023]

    w0 = u[..., 0] | (u[..., 1] << 10) | (u[..., 2] << 20) | ((u[..., 3] & 0x3) << 30)
    w1 = (u[..., 3] >> 2) | (u[..., 4] << 8) | (u[..., 5] << 18) | ((u[..., 6] & 0xF) << 28)
    w2 = (u[..., 6] >> 4) | (u[..., 7] << 6) | (u[..., 8] << 16) | ((u[..., 9] & 0x3F) << 26)
    w3 = (u[..., 9] >> 6) | (u[..., 10] << 4) | (u[..., 11] << 14) | ((u[..., 12] & 0xFF) << 24)
    w4 = (u[..., 12] >> 8) | (u[..., 13] << 2) | (u[..., 14] << 12) | (u[..., 15] << 22)

    main = torch.stack((w0, w1, w2, w3), dim=-1).reshape(n, g_cnt, 32)
    packed = torch.cat((main, w4), dim=-1).to(torch.int32).reshape(n, words)
    q.copy_(packed)
    sc.copy_(s_h)
    return q, sc


def unpack_stream_int10(
    q_i10: torch.Tensor,
    sc_f16: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unpack (Q [N, G*40] int32, Sc [N, G] float16) -> [N, G*128] BF16."""
    if q_i10.ndim != 2 or q_i10.shape[1] % WORDS_PER_GROUP != 0:
        raise ValueError(f"Expected [N, k*40] int32 packed tensor, got {tuple(q_i10.shape)}")
    n, words = q_i10.shape
    g_cnt = words // WORDS_PER_GROUP
    d_tot = g_cnt * GROUP
    q_c, sc_c = q_i10.contiguous(), sc_f16.contiguous()
    s = torch.empty((n, d_tot), dtype=torch.bfloat16, device=q_c.device) if out is None else out
    if n == 0 or q_c.device.type == "meta":
        return s

    if (
        q_c.is_cuda and q_c.dtype == torch.int32
        and sc_c.is_cuda and sc_c.dtype == torch.float16
        and s.is_cuda and s.dtype == torch.bfloat16 and s.is_contiguous()
    ):
        mod = _module(q_c.device)
        if mod is not None:
            grid = (n * g_cnt + 7) // 8
            mod.launch("dequant_stream_int10", grid, 256, q_c, sc_c, s, n, d_tot)
            return s

    # Unsigned 32-bit bit-extraction in int64 matching stream_int10.cu:warp_dequant_h128_128
    p = q_c.view(n, g_cnt, WORDS_PER_GROUP).to(torch.int64) & 0xFFFFFFFF
    main = p[:, :, :32].view(n, g_cnt, 8, 4)
    w0, w1, w2, w3 = main[..., 0], main[..., 1], main[..., 2], main[..., 3]
    w4 = p[:, :, 32:40]

    u0 = w0 & 0x3FF
    u1 = (w0 >> 10) & 0x3FF
    u2 = (w0 >> 20) & 0x3FF
    u3 = (w0 >> 30) | ((w1 & 0xFF) << 2)
    u4 = (w1 >> 8) & 0x3FF
    u5 = (w1 >> 18) & 0x3FF
    u6 = (w1 >> 28) | ((w2 & 0x3F) << 4)
    u7 = (w2 >> 6) & 0x3FF
    u8 = (w2 >> 16) & 0x3FF
    u9 = (w2 >> 26) | ((w3 & 0xF) << 6)
    u10 = (w3 >> 4) & 0x3FF
    u11 = (w3 >> 14) & 0x3FF
    u12 = (w3 >> 24) | ((w4 & 0x3) << 8)
    u13 = (w4 >> 2) & 0x3FF
    u14 = (w4 >> 12) & 0x3FF
    u15 = (w4 >> 22) & 0x3FF

    q_s = torch.stack((u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15), dim=-1) - 512
    y = q_s.reshape(n, g_cnt, GROUP).float() * sc_c.float().unsqueeze(-1)
    y = h128_butterfly(y)
    s.copy_(y.view(n, d_tot).to(torch.bfloat16))
    return s


def mix_out_stream_int10(
    q_i10: torch.Tensor,
    sc_f16: torch.Tensor,
    out_branch: torch.Tensor,
    post: torch.Tensor,
    res: torch.Tensor,
    first: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused in-place mHC mix_out / mix_first_out directly on H128+INT10 resident streams."""
    n, words = q_i10.shape
    g_cnt = words // WORDS_PER_GROUP
    d_tot = g_cnt * GROUP
    d = d_tot // STREAMS
    if words % WORDS_PER_GROUP != 0 or d_tot != STREAMS * d or d % GROUP != 0:
        raise ValueError(f"Expected [N, 4*(D//128)*40] packed tensor, got {tuple(q_i10.shape)}")
    if n == 0 or q_i10.device.type == "meta":
        return q_i10, sc_f16

    if (
        q_i10.is_cuda
        and q_i10.dtype == torch.int32
        and q_i10.is_contiguous()
        and sc_f16.is_cuda
        and sc_f16.dtype == torch.float16
        and sc_f16.is_contiguous()
        and out_branch.is_cuda
        and out_branch.dtype == torch.bfloat16
        and post.is_cuda
        and post.dtype == torch.bfloat16
        and res.is_cuda
        and res.dtype == torch.bfloat16
    ):
        mod = _module(q_i10.device)
        if mod is not None:
            gd = d // GROUP
            grid = (n * gd + 3) // 4
            if first is None:
                mod.launch(
                    "mix_out_stream_int10", grid, 128,
                    q_i10, sc_f16, out_branch.contiguous(), post.contiguous(), res.contiguous(), n, d,
                )
            else:
                out0, post0, res0 = first
                mod.launch(
                    "mix_first_out_stream_int10", grid, 128,
                    out0.contiguous(), post0.contiguous(), res0.contiguous(),
                    q_i10, sc_f16, out_branch.contiguous(), post.contiguous(), res.contiguous(), n, d,
                )
            return q_i10, sc_f16

    s = unpack_stream_int10(q_i10, sc_f16).view(n, STREAMS, d).float()
    if first is not None:
        o0, p0, r0 = first
        r0f = r0.view(n, STREAMS, STREAMS).float()
        s = (torch.bmm(r0f, s) + p0.float().unsqueeze(-1) * o0.float().unsqueeze(1)).to(torch.bfloat16).float()
    rf = res.view(n, STREAMS, STREAMS).float()
    s = (torch.bmm(rf, s) + post.float().unsqueeze(-1) * out_branch.float().unsqueeze(1)).to(torch.bfloat16)
    return pack_stream_int10(s.view(n, d_tot), out_q=q_i10, out_sc=sc_f16)


class StreamInt10Store:
    """Drop-in GPU-resident H128+INT10 G128 residual store (10.69 GB @ T=343,755 -> waiting=0 on 32 GB)."""

    def __init__(self, tokens: int, device: torch.device | str = "cuda", d_total: int = D_TOTAL) -> None:
        if d_total % GROUP != 0:
            raise ValueError(f"d_total must be a multiple of {GROUP}, got {d_total}")
        self.tokens = int(tokens)
        self.d_total = int(d_total)
        self.device = torch.device(device)
        g_cnt = self.d_total // GROUP
        self.q = torch.empty((self.tokens, g_cnt * WORDS_PER_GROUP), dtype=torch.int32, device=self.device)
        self.sc = torch.empty((self.tokens, g_cnt), dtype=torch.float16, device=self.device)

    @property
    def nbytes(self) -> int:
        return self.q.nbytes + self.sc.nbytes

    def load_piece(self, a: int, b: int, dst: Optional[torch.Tensor] = None) -> torch.Tensor:
        return unpack_stream_int10(self.q[a:b], self.sc[a:b], out=dst)

    def store_piece(self, a: int, b: int, s_bf16: torch.Tensor) -> None:
        pack_stream_int10(s_bf16, out_q=self.q[a:b], out_sc=self.sc[a:b])

    def mix_out_piece(
        self,
        a: int,
        b: int,
        out_branch: torch.Tensor,
        post: torch.Tensor,
        res: torch.Tensor,
        first: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        mix_out_stream_int10(self.q[a:b], self.sc[a:b], out_branch, post, res, first=first)

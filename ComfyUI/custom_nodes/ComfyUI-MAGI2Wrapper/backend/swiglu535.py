"""Fused INT8 Tensor Core Triton kernels for SwiGLU-535, W4A8-ConvRot, and INT8-ConvRot.

Zero external build requirements (pure Python + PyTorch + optional Triton).
All kernels are safely gated on CUDA + Triton + native INT8 Tensor Core support
(sm_80+, explicitly excluding Blackwell Ultra sm_103 / B300 where INT8 MMA is
throttled) and return ``None`` on CPU, unsupported GPUs, or incompatible shapes
so callers fall back seamlessly to the portable BF16 unpack path.

Formats accelerated:
  - ``swiglu_53_convrot`` (MoE ``W_gate_up``): zero-scratch fused 5-bit gate +
    3-bit up register dequant + INT8xINT8->INT32 Tensor Core grouped GEMM +
    FP32 clamped SwiGLU7 epilogue -> ``[M, F]`` BF16 directly.
  - ``lm5_bp_convrot`` (MoE ``W_down``): bitplane 4+1 -> INT8 direct unpack
    (half the scratch of BF16) + W8A8 INT8 Tensor Core grouped GEMM.
  - ``asym_w4a8_int8`` (W4A8-ConvRot): bit-exact 4-bit LUT + FP8 relative scale
    -> INT8 direct unpack + W8A8 INT8 Tensor Core grouped GEMM.
  - ``int8_tensorwise`` (INT8-ConvRot): direct W8A8 INT8 Tensor Core grouped GEMM.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from operator import index
from typing import Optional

import torch

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except (ImportError, OSError, RuntimeError):
    triton = None

_failed_int8_tc: set[torch.device] = set()
_failed_swiglu535: set[torch.device] = set()
_failed_w4a8: set[torch.device] = set()

# Crossover tokens/expert below which fused 5+3 register-dequant beats 2-step unpack+W8A8.
# Fused register-dequant eliminates all W_i8 scratch and [M, 2*F] intermediate buffers and
# beats 2-step across every measured consumer/workstation regime up to 1M tokens/expert.
FUSED_M_THRESHOLD = int(os.environ.get("MAGI2_SWIGLU535_FUSED_M", "1000000"))


def can_use_int8_tensor_cores(device) -> bool:
    """Return True when ``device`` supports fast native INT8 Tensor Core Triton kernels.

    Explicitly excludes Blackwell Ultra ``sm_103`` (B300 / GB300) where native INT8
    Tensor Core MMA suffers a severe throughput cliff relative to BF16/FP4.
    Override with ``MAGI2_INT8_TC=0`` (disable) or ``MAGI2_INT8_TC=auto`` (default).
    """
    env = os.environ.get("MAGI2_INT8_TC", "auto").strip().lower()
    if env in ("0", "false", "off", "no"):
        return False
    if triton is None or torch.version.hip or not torch.cuda.is_available():
        return False
    dev = torch.device(device)
    if dev.type != "cuda" or dev in _failed_int8_tc:
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    if major < 8:
        return False
    # Blackwell Ultra (B300 / GB300, sm_103) INT8 MMA cliff -> fall back to BF16.
    if (major, minor) == (10, 3):
        return False
    return True


def can_use_fused_swiglu535(device, gate_parts, down_parts) -> bool:
    """Return True when packed SwiGLU-535 gate/down parts can execute on fused INT8 Tensor Cores."""
    dev = torch.device(device)
    if not can_use_int8_tensor_cores(dev) or dev in _failed_swiglu535:
        return False
    if len(gate_parts) != 4 or len(down_parts) != 4:
        return False
    gp, gs, gl5, gl3 = gate_parts
    dl, dh, ds, dl5 = down_parts
    if (
        gp.device != dev or dl.device != dev
        or gp.ndim != 3 or dl.ndim != 3
        or gp.dtype != torch.uint8 or gs.dtype != torch.float32
        or gl5.dtype != torch.int8 or gl3.dtype != torch.int8
        or dl.dtype != torch.uint8 or dh.dtype != torch.uint8
        or ds.dtype != torch.float32 or dl5.dtype != torch.int8
    ):
        return False
    _, f_dim, k_dim = gp.shape
    _, d_dim, f_half = dl.shape
    return (
        f_dim > 0 and k_dim > 0 and d_dim > 0
        and k_dim % 64 == 0 and f_dim % 64 == 0 and d_dim % 64 == 0
        and f_half * 2 == f_dim
        and gl5.shape == (32,) and gl3.shape == (8,) and dl5.shape == (32,)
        and gl3.data_ptr() % 4 == 0 and dl.data_ptr() % 4 == 0
        and gp.is_contiguous() and gs.is_contiguous() and gl5.is_contiguous() and gl3.is_contiguous()
        and dl.is_contiguous() and dh.is_contiguous() and ds.is_contiguous() and dl5.is_contiguous()
    )


def should_use_fused_gate_up(groups) -> bool:
    """Choose between fused 5+3 register-dequant (default) and 2-step unpack+W8A8."""
    mode = os.environ.get("MAGI2_SWIGLU535_MODE", "auto").strip().lower()
    if mode == "fused":
        return True
    if mode == "2step":
        return False
    active_e = max(1, sum(1 for c in groups.counts if c > 0))
    avg_m = groups.rows / active_e
    return avg_m <= FUSED_M_THRESHOLD


# ---------------------------------------------------------------------------
# Ring-buffered pinned tile-table pool (zero per-batch cudaHostAlloc churn!)
# ---------------------------------------------------------------------------

class _PinnedTileBuffer:
    """Ring-buffered pinned host staging for zero-cudaHostAlloc tile table uploads.

    Gracefully falls back to pageable staging if host pinning fails.
    """
    RING = 16

    def __init__(self, initial_tiles: int = 4096):
        self.cap = initial_tiles
        self._pageable = False
        self.hosts: list[torch.Tensor] = []
        self.events: list[Optional[torch.cuda.Event]] = [None] * self.RING
        self.slot = 0
        self._alloc(initial_tiles)

    def _alloc(self, cap: int) -> None:
        # Allocate outside inference_mode so the global ring buffer can be copied into
        # both inside and outside torch.inference_mode() contexts.
        with torch.inference_mode(False):
            if not self._pageable:
                try:
                    self.hosts = [
                        torch.empty((cap, 3), dtype=torch.int32, device="cpu", pin_memory=True)
                        for _ in range(self.RING)
                    ]
                    self.cap = cap
                    return
                except (RuntimeError, MemoryError):
                    self._pageable = True
            self.hosts = [
                torch.empty((cap, 3), dtype=torch.int32, device="cpu")
                for _ in range(self.RING)
            ]
            self.cap = cap

    def upload(self, tiles: list[tuple[int, int, int]], device: torch.device) -> torch.Tensor:
        n = len(tiles)
        if n == 0:
            return torch.empty((0, 3), dtype=torch.int32, device=device)
        if n > self.cap:
            for ev in self.events:
                if ev is not None:
                    ev.synchronize()
            self.events = [None] * self.RING
            self._alloc(max(n, self.cap * 2))

        s = self.slot
        self.slot = (s + 1) % self.RING
        ev = self.events[s]
        if ev is not None:
            ev.synchronize()
            self.events[s] = None

        src = torch.tensor(tiles, dtype=torch.int32, device="cpu")
        self.hosts[s][:n].copy_(src)
        dev_slice = torch.empty((n, 3), dtype=torch.int32, device=device)
        dev_slice.copy_(self.hosts[s][:n], non_blocking=not self._pageable)
        if not self._pageable:
            self.events[s] = torch.cuda.current_stream(device).record_event()
        return dev_slice


_TILE_POOL: dict[int, _PinnedTileBuffer] = {}


def _get_tile_pool(device: torch.device) -> _PinnedTileBuffer:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pool = _TILE_POOL.get(idx)
    if pool is None:
        pool = _PinnedTileBuffer()
        _TILE_POOL[idx] = pool
    return pool


class TileGroups:
    """One routed row batch with reusable zero-cudaHostAlloc tile table upload."""

    def __init__(self, counts, *, bm: Optional[int] = None):
        if isinstance(counts, TileGroups):
            self.counts = counts.counts
            self.rows = counts.rows
            self.bm = bm or counts.bm
        else:
            self.counts = tuple(index(n) for n in counts)
            if any(n < 0 for n in self.counts):
                raise ValueError("Expert row counts cannot be negative")
            self.rows = sum(self.counts)
            if bm is not None:
                self.bm = bm
            else:
                avg = self.rows / max(1, sum(1 for c in self.counts if c > 0))
                if avg >= 128:
                    self.bm = 128
                elif avg >= 48:
                    self.bm = 64
                else:
                    self.bm = 32
        self._table: Optional[torch.Tensor] = None
        self._table_bm: Optional[int] = None
        self._table_stream = None

    def device_table(self, device: torch.device, bm: Optional[int] = None) -> torch.Tensor:
        use_bm = bm or self.bm
        stream = torch.cuda.current_stream(device)
        if (
            self._table is not None
            and self._table_bm == use_bm
            and self._table.device == device
            and self._table_stream == stream
        ):
            return self._table
        tiles = []
        offset = 0
        for i, count in enumerate(self.counts):
            if count:
                end = offset + count
                for start in range(offset, end, use_bm):
                    tiles.append((start, end, i))
                offset = end
        self._table = _get_tile_pool(device).upload(tiles, device)
        self._table_bm = use_bm
        self._table_stream = stream
        return self._table


def prepare_tile_groups(counts) -> TileGroups:
    if isinstance(counts, TileGroups):
        return counts
    if hasattr(counts, "counts"):
        return TileGroups(counts.counts)
    return TileGroups(counts)


@lru_cache(maxsize=8)
def _h16_fp32(device: torch.device) -> torch.Tensor:
    base = 1.0 - 2.0 * torch.eye(4, dtype=torch.float32, device="cpu").flip(1)
    return (torch.kron(base, base) / 4.0).to(device=device, dtype=torch.float32).contiguous()


# ---------------------------------------------------------------------------
# Triton Kernels
# ---------------------------------------------------------------------------

if triton is not None:
    @triton.jit
    def _e4m3_decode(x):
        v = x.to(tl.uint16)
        bits = ((v & 127) << 7) | ((v & 128) << 8)
        f = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        return tl.where((v & 127) == 127, float("nan"), f * 256.0)

    @triton.jit
    def _quant_rows_int8_1pass_kernel(
        X_ptr, Q_ptr, S_ptr, M, K: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(X_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x))
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(x * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(Q_ptr + row * K + offs, q, mask=mask)
        tl.store(S_ptr + row, scale)

    @triton.jit
    def _quant_rows_int8_kernel(
        X_ptr, Q_ptr, S_ptr, M, K: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        amax = 0.0
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X_ptr + row * K + offs, mask=offs < K, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x)))
        scale = tl.maximum(amax / 127.0, 1e-8)
        inv = 1.0 / scale
        tl.store(S_ptr + row, scale)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X_ptr + row * K + offs, mask=offs < K, other=0.0).to(tl.float32)
            q = tl.clamp(libdevice.rint(x * inv), -127.0, 127.0).to(tl.int8)
            tl.store(Q_ptr + row * K + offs, q, mask=offs < K)

    @triton.jit
    def _grouped_w8a8_int8_kernel(
        Xq, Xs, Wq, Ws, Y, Tiles, num_tiles,
        N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """True W8A8 INT8xINT8 -> INT32 Tensor Core grouped GEMM."""
        pid = tl.program_id(0)
        n_blocks = N // BN
        group_size = GROUP_M * n_blocks
        group_id = pid // group_size
        first_tile = group_id * GROUP_M
        group_m = tl.minimum(num_tiles - first_tile, GROUP_M)
        in_group = pid % group_size
        tile = first_tile + (in_group % group_m)
        col = (in_group // group_m) * BN + tl.arange(0, BN)

        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2).to(tl.int64)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = Wq + expert * (N * K)
        acc = tl.zeros((BM, BN), tl.int32)
        for t in range(0, K // BK):
            a = tl.load(Xq + row[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0)
            b = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK))
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
        xs = tl.load(Xs + row, mask=row < end, other=0.0)
        ws = tl.load(Ws + expert * N + col)
        out = acc.to(tl.float32) * (xs[:, None] * ws[None, :])
        tl.store(Y + row[:, None] * N + col[None, :], out.to(tl.bfloat16), mask=row[:, None] < end)

    @triton.jit
    def _unpack_swiglu53_to_int8_kernel(
        Packed_ptr,
        Lut5_ptr,
        Lut3_ptr,
        OutQ_ptr,
        F_ROWS: tl.constexpr,
        K_COLS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        row_blocks = (F_ROWS * K_COLS) // BLOCK
        e = pid // row_blocks
        off = (pid % row_blocks) * BLOCK + tl.arange(0, BLOCK)
        raw = tl.load(Packed_ptr + e * (F_ROWS * K_COLS) + off).to(tl.int32)
        g = tl.load(Lut5_ptr + (raw & 31))
        p3 = Lut3_ptr.to(tl.pointer_type(tl.uint32))
        l3_0 = tl.load(p3 + 0)
        l3_1 = tl.load(p3 + 1)
        c3 = raw >> 5
        word3 = tl.where(c3 < 4, l3_0, l3_1)
        u = (word3 >> ((c3 & 3).to(tl.uint32) * 8)).to(tl.int8)
        dst_e = OutQ_ptr + e * (2 * F_ROWS * K_COLS)
        tl.store(dst_e + off, g)
        tl.store(dst_e + F_ROWS * K_COLS + off, u)

    @triton.jit
    def _unpack_lm5_bitplane_to_int8_kernel(
        Lo_ptr,
        Hi_ptr,
        Lut5_ptr,
        OutQ_ptr,
        BLOCK_HI: tl.constexpr,
    ):
        base_hi = tl.program_id(0).to(tl.int64) * BLOCK_HI
        offs_hi = base_hi + tl.arange(0, BLOCK_HI)
        lo_u32 = tl.load(Lo_ptr.to(tl.pointer_type(tl.uint32)) + offs_hi)
        hi_u8 = tl.load(Hi_ptr + offs_hi).to(tl.uint32)
        k = tl.arange(0, 8)[None, :].to(tl.uint32)
        lo_nib = (lo_u32[:, None] >> (k * 4)) & 15
        hi_bit = (hi_u8[:, None] >> k) & 1
        code5 = (lo_nib | (hi_bit << 4)).to(tl.int32)
        val = tl.load(Lut5_ptr + code5)
        out_offs = base_hi * 8 + tl.arange(0, BLOCK_HI)[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(OutQ_ptr + out_offs, val)

    @triton.jit
    def _unpack_asym_w4a8_to_int8_kernel(
        Q_ptr,
        SRel_ptr,
        Lut_ptr,
        OutQ_ptr,
        BLOCK: tl.constexpr,
    ):
        base = tl.program_id(0).to(tl.int64) * BLOCK
        idx = base + tl.arange(0, BLOCK)
        v = tl.load(Q_ptr + idx).to(tl.int32)
        rel = _e4m3_decode(tl.load(SRel_ptr + (idx >> 3)))
        a = tl.load(Lut_ptr + (v & 15))
        b = tl.load(Lut_ptr + ((v >> 4) & 15))
        first = tl.clamp(libdevice.rint(a * rel), -127.0, 127.0).to(tl.int8)
        second = tl.clamp(libdevice.rint(b * rel), -127.0, 127.0).to(tl.int8)
        out = tl.interleave(first, second)
        tl.store(OutQ_ptr + base * 2 + tl.arange(0, BLOCK * 2), out)

    @triton.jit
    def _unpack_asym_w4a8_to_int8_masked_kernel(
        Q_ptr,
        SRel_ptr,
        Lut_ptr,
        OutQ_ptr,
        N_BYTES,
        BLOCK: tl.constexpr,
    ):
        base = tl.program_id(0).to(tl.int64) * BLOCK
        idx = base + tl.arange(0, BLOCK)
        mask = idx < N_BYTES
        v = tl.load(Q_ptr + idx, mask=mask, other=0).to(tl.int32)
        rel = _e4m3_decode(tl.load(SRel_ptr + (idx >> 3), mask=mask, other=0))
        a = tl.load(Lut_ptr + (v & 15))
        b = tl.load(Lut_ptr + ((v >> 4) & 15))
        first = tl.clamp(libdevice.rint(a * rel), -127.0, 127.0).to(tl.int8)
        second = tl.clamp(libdevice.rint(b * rel), -127.0, 127.0).to(tl.int8)
        out = tl.interleave(first, second)
        out_idx = base * 2 + tl.arange(0, BLOCK * 2)
        tl.store(OutQ_ptr + out_idx, out, mask=out_idx < (N_BYTES * 2))

    @triton.jit
    def _fused_swiglu53_w8a8_grouped_kernel(
        Xq_ptr,
        Xs_ptr,
        Wpack_ptr,
        Wscale_ptr,
        Lut5_ptr,
        Lut3_ptr,
        Out_ptr,
        Tiles_ptr,
        num_tiles,
        F_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_blocks = F_DIM // BN
        group_size = GROUP_M * n_blocks
        group_id = pid // group_size
        first_tile = group_id * GROUP_M
        group_m = tl.minimum(num_tiles - first_tile, GROUP_M)
        in_group = pid % group_size
        tile = first_tile + (in_group % group_m)
        col = (in_group // group_m) * BN + tl.arange(0, BN)

        start = tl.load(Tiles_ptr + tile * 3)
        end = tl.load(Tiles_ptr + tile * 3 + 1)
        expert = tl.load(Tiles_ptr + tile * 3 + 2).to(tl.int64)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)

        # Keep 8-entry LUT3 in 2x uint32 registers (halves L1 gather traffic inside K-loop).
        p3 = Lut3_ptr.to(tl.pointer_type(tl.uint32))
        l3_0 = tl.load(p3 + 0)
        l3_1 = tl.load(p3 + 1)

        w_base = Wpack_ptr + expert * (F_DIM * K_DIM)
        acc_g = tl.zeros((BM, BN), tl.int32)
        acc_u = tl.zeros((BM, BN), tl.int32)

        for t in range(0, K_DIM // BK):
            k_off = kk[None, :] + t * BK
            a = tl.load(Xq_ptr + row[:, None] * K_DIM + k_off, mask=row[:, None] < end, other=0)
            raw = tl.load(w_base + col[:, None] * K_DIM + k_off).to(tl.int32)
            bg = tl.load(Lut5_ptr + (raw & 31))
            c3 = raw >> 5
            word3 = tl.where(c3 < 4, l3_0, l3_1)
            bu = (word3 >> ((c3 & 3).to(tl.uint32) * 8)).to(tl.int8)
            acc_g = tl.dot(a, tl.trans(bg), acc_g, out_dtype=tl.int32)
            acc_u = tl.dot(a, tl.trans(bu), acc_u, out_dtype=tl.int32)

        xs = tl.load(Xs_ptr + row, mask=row < end, other=0.0)
        s_base = Wscale_ptr + expert * (2 * F_DIM)
        sg = tl.load(s_base + col)
        su = tl.load(s_base + F_DIM + col)

        gate = acc_g.to(tl.float32) * (xs[:, None] * sg[None, :])
        up = acc_u.to(tl.float32) * (xs[:, None] * su[None, :])
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        h = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(Out_ptr + row[:, None] * F_DIM + col[None, :], h.to(tl.bfloat16), mask=row[:, None] < end)

    @triton.jit
    def _h4_convrot_step(x, N_BLKS: tl.constexpr):
        """One orthonormal (H4 / 2) Radix-4 ConvRot butterfly stage + cyclic axis shift."""
        t = tl.reshape(x, (N_BLKS, 64, 2, 2))
        e, o = tl.split(t)
        x0, x2 = tl.split(e)
        x1, x3 = tl.split(o)
        s = 0.5 * ((x0 + x1) + (x2 + x3))
        y0 = s - x3
        y1 = s - x2
        y2 = s - x1
        y3 = s - x0
        p0 = tl.join(y0, y2)
        p1 = tl.join(y1, y3)
        y = tl.reshape(tl.join(p0, p1), (N_BLKS, 64, 4))
        return tl.reshape(tl.trans(y, 0, 2, 1), (N_BLKS, 64, 4))

    @triton.jit
    def _rotate256_quant_int8_1pass_kernel(
        X_ptr,
        OutQ_ptr,
        OutS_ptr,
        stride_xm,
        D: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, D)
        h = tl.load(X_ptr + row * stride_xm + offs).to(tl.float32)

        x = tl.reshape(h, (N_BLKS, 64, 4))
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        rot = tl.reshape(x, (D,))

        amax = tl.max(tl.abs(rot))
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(rot * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(OutS_ptr + row, scale)
        tl.store(OutQ_ptr + row * D + offs, q)

    @triton.jit
    def _swiglu7_rot256_quant_int8_1pass_kernel(
        Pair_ptr,
        OutQ_ptr,
        OutS_ptr,
        F_DIM: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, F_DIM)
        p_base = row * (2 * F_DIM)
        g = tl.load(Pair_ptr + p_base + offs).to(tl.float32)
        u = tl.load(Pair_ptr + p_base + F_DIM + offs).to(tl.float32)
        g = tl.minimum(g, 7.0)
        u = tl.clamp(u, -7.0, 7.0)
        h = g * tl.sigmoid(1.702 * g) * (u + 1.0)

        x = tl.reshape(h, (N_BLKS, 64, 4))
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        rot = tl.reshape(x, (F_DIM,))

        amax = tl.max(tl.abs(rot))
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(rot * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(OutS_ptr + row, scale)
        tl.store(OutQ_ptr + row * F_DIM + offs, q)

    @triton.jit
    def _rotate256_quant_int8_kernel(
        X_ptr,
        H16_ptr,
        OutQ_ptr,
        OutS_ptr,
        stride_xm,
        D: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
        h16 = tl.load(H16_ptr + idx)
        in_base = row * stride_xm
        out_base = row * D

        amax = 0.0
        for b in tl.static_range(N_BLKS):
            v = tl.load(X_ptr + in_base + b * 256 + idx).to(tl.float32)
            rot = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
            amax = tl.maximum(amax, tl.max(tl.abs(rot)))

        scale = tl.maximum(amax / 127.0, 1e-8)
        inv = 1.0 / scale
        tl.store(OutS_ptr + row, scale)

        for b in tl.static_range(N_BLKS):
            v = tl.load(X_ptr + in_base + b * 256 + idx).to(tl.float32)
            rot = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
            q = tl.clamp(libdevice.rint(rot * inv), -127.0, 127.0).to(tl.int8)
            tl.store(OutQ_ptr + out_base + b * 256 + idx, q)

    @triton.jit
    def _swiglu7_rot256_quant_int8_kernel(
        Pair_ptr,
        H16_ptr,
        OutQ_ptr,
        OutS_ptr,
        F_DIM: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
        h16 = tl.load(H16_ptr + idx)
        p_base = row * (2 * F_DIM)
        o_base = row * F_DIM

        amax = 0.0
        for b in tl.static_range(N_BLKS):
            g = tl.load(Pair_ptr + p_base + b * 256 + idx).to(tl.float32)
            u = tl.load(Pair_ptr + p_base + F_DIM + b * 256 + idx).to(tl.float32)
            g = tl.minimum(g, 7.0)
            u = tl.clamp(u, -7.0, 7.0)
            h = g * tl.sigmoid(1.702 * g) * (u + 1.0)
            rot = tl.dot(tl.dot(h16, h, input_precision="ieee"), h16, input_precision="ieee")
            amax = tl.maximum(amax, tl.max(tl.abs(rot)))

        scale = tl.maximum(amax / 127.0, 1e-8)
        inv = 1.0 / scale
        tl.store(OutS_ptr + row, scale)

        for b in tl.static_range(N_BLKS):
            g = tl.load(Pair_ptr + p_base + b * 256 + idx).to(tl.float32)
            u = tl.load(Pair_ptr + p_base + F_DIM + b * 256 + idx).to(tl.float32)
            g = tl.minimum(g, 7.0)
            u = tl.clamp(u, -7.0, 7.0)
            h = g * tl.sigmoid(1.702 * g) * (u + 1.0)
            rot = tl.dot(tl.dot(h16, h, input_precision="ieee"), h16, input_precision="ieee")
            q = tl.clamp(libdevice.rint(rot * inv), -127.0, 127.0).to(tl.int8)
            tl.store(OutQ_ptr + o_base + b * 256 + idx, q)


# ---------------------------------------------------------------------------
# Python Wrappers
# ---------------------------------------------------------------------------

def unpack_swiglu53_to_int8(data: list[torch.Tensor]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Decode ``swiglu_53_convrot`` [packed, scales, lut5, lut3] -> (int8 [E, 2*F, K], fp32 [E, 2*F])."""
    if len(data) != 4:
        return None
    packed, scales, lut5, lut3 = data
    if (
        not packed.is_cuda
        or not can_use_int8_tensor_cores(packed.device)
        or packed.device in _failed_swiglu535
        or packed.ndim != 3
        or packed.dtype != torch.uint8
        or scales.dtype != torch.float32
        or lut5.dtype != torch.int8
        or lut3.dtype != torch.int8
        or lut5.shape != (32,)
        or lut3.shape != (8,)
        or lut3.data_ptr() % 4 != 0
        or not (packed.is_contiguous() and scales.is_contiguous() and lut5.is_contiguous() and lut3.is_contiguous())
    ):
        return None
    e, f_dim, k_dim = packed.shape
    if e == 0 or (f_dim * k_dim) % 1024 != 0 or tuple(scales.shape) != (e, 2 * f_dim):
        return None
    block = 2048 if (f_dim * k_dim) % 2048 == 0 else 1024
    try:
        with torch.cuda.device(packed.device):
            out_q = torch.empty((e, 2 * f_dim, k_dim), dtype=torch.int8, device=packed.device)
            _unpack_swiglu53_to_int8_kernel[(e * (f_dim * k_dim // block),)](
                packed, lut5, lut3, out_q, f_dim, k_dim, block, num_warps=4,
            )
        return out_q, scales
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(packed.device)
        log.warning("MAGI-2 unpack_swiglu53_to_int8 unavailable on %s, falling back: %s", packed.device, exc)
        return None


def unpack_lm5_bp_to_int8(data: list[torch.Tensor]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Decode ``lm5_bp_convrot`` [lo, hi, scales, lut5] -> (int8 [E, N, K], fp32 [E, N])."""
    if len(data) != 4:
        return None
    lo, hi, scales, lut5 = data
    if (
        not lo.is_cuda
        or not can_use_int8_tensor_cores(lo.device)
        or lo.device in _failed_swiglu535
        or lo.ndim != 3
        or lo.dtype != torch.uint8
        or hi.dtype != torch.uint8
        or scales.dtype != torch.float32
        or lut5.dtype != torch.int8
        or lut5.shape != (32,)
        or lo.data_ptr() % 4 != 0
        or not (lo.is_contiguous() and hi.is_contiguous() and scales.is_contiguous() and lut5.is_contiguous())
    ):
        return None
    e, n_dim, k_half = lo.shape
    k_dim = k_half * 2
    if (
        e == 0
        or k_dim % 8 != 0
        or tuple(hi.shape) != (e, n_dim, k_dim // 8)
        or tuple(scales.shape) != (e, n_dim)
        or hi.numel() % 128 != 0
    ):
        return None
    hi_n = hi.numel()
    block_hi = 512 if hi_n % 512 == 0 else (256 if hi_n % 256 == 0 else 128)
    try:
        with torch.cuda.device(lo.device):
            out_q = torch.empty((e, n_dim, k_dim), dtype=torch.int8, device=lo.device)
            _unpack_lm5_bitplane_to_int8_kernel[(hi_n // block_hi,)](
                lo, hi, lut5, out_q, block_hi, num_warps=4,
            )
        return out_q, scales
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(lo.device)
        log.warning("MAGI-2 unpack_lm5_bp_to_int8 unavailable on %s, falling back: %s", lo.device, exc)
        return None


def unpack_asym_w4a8_to_int8(data: list[torch.Tensor]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Decode ``asym_w4a8_int8`` [q, s_rel, s_channel, lut] bit-exact to (int8 [..., N, K], fp32 [..., N])."""
    if len(data) != 4:
        return None
    q, s_rel, s_channel, lut = data
    if (
        not q.is_cuda
        or not can_use_int8_tensor_cores(q.device)
        or q.device in _failed_w4a8
        or q.ndim not in (2, 3)
        or q.dtype != torch.int8
        or s_rel.dtype != torch.float8_e4m3fn
        or s_channel.dtype != torch.float32
        or lut.dtype != torch.float32
        or lut.shape != (16,)
        or q.shape[-1] % 8 != 0
        or tuple(s_rel.shape) != (*q.shape[:-1], q.shape[-1] // 8)
        or tuple(s_channel.shape) != tuple(q.shape[:-1])
        or not (q.is_contiguous() and s_rel.is_contiguous() and s_channel.is_contiguous() and lut.is_contiguous())
    ):
        return None
    n_bytes = q.numel()
    if n_bytes == 0:
        return None
    k = q.shape[-1] * 2
    block = 1024
    try:
        with torch.cuda.device(q.device):
            out_q = torch.empty((*q.shape[:-1], k), dtype=torch.int8, device=q.device)
            if n_bytes % block == 0:
                _unpack_asym_w4a8_to_int8_kernel[(n_bytes // block,)](
                    q, s_rel.view(torch.uint8), lut, out_q, BLOCK=block, num_warps=4,
                )
            else:
                _unpack_asym_w4a8_to_int8_masked_kernel[((n_bytes + block - 1) // block,)](
                    q, s_rel.view(torch.uint8), lut, out_q, n_bytes, BLOCK=block, num_warps=4,
                )
        return out_q, s_channel
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_w4a8.add(q.device)
        log.warning("MAGI-2 unpack_asym_w4a8_to_int8 unavailable on %s, falling back: %s", q.device, exc)
        return None


def rotate256_quant_int8(x: torch.Tensor) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fused ConvRot-256 + per-row INT8 quantization: [M, D] bf16 -> ([M, D] int8, [M] fp32)."""
    if (
        not x.is_cuda
        or not can_use_int8_tensor_cores(x.device)
        or x.device in _failed_swiglu535
        or x.ndim != 2
        or x.shape[0] == 0
        or x.shape[1] % 256 != 0
        or x.stride(1) != 1
    ):
        return None
    m, d = x.shape
    stride_xm = x.stride(0)
    n_blks = d // 256
    is_pow2 = (n_blks & (n_blks - 1)) == 0
    try:
        with torch.cuda.device(x.device):
            xq = torch.empty((m, d), dtype=torch.int8, device=x.device)
            xs = torch.empty((m,), dtype=torch.float32, device=x.device)
            if is_pow2 and d <= 4096:
                _rotate256_quant_int8_1pass_kernel[(m,)](
                    x, xq, xs, stride_xm, D=d, N_BLKS=n_blks, num_warps=2 if d <= 2048 else 4,
                )
            else:
                _rotate256_quant_int8_kernel[(m,)](
                    x, _h16_fp32(x.device), xq, xs, stride_xm, D=d, N_BLKS=n_blks, num_warps=4,
                )
        return xq, xs
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(x.device)
        log.warning("MAGI-2 rotate256_quant_int8 unavailable on %s, falling back: %s", x.device, exc)
        return None


def swiglu7_rot256_quant_int8(pair: torch.Tensor) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fused SwiGLU7 + ConvRot-256 + per-row INT8 quant: [M, 2*F] bf16 -> ([M, F] int8, [M] fp32)."""
    if (
        not pair.is_cuda
        or not can_use_int8_tensor_cores(pair.device)
        or pair.device in _failed_swiglu535
        or pair.ndim != 2
        or pair.shape[0] == 0
        or pair.shape[1] % 512 != 0
        or not pair.is_contiguous()
    ):
        return None
    m, two_f = pair.shape
    f_dim = two_f // 2
    n_blks = f_dim // 256
    is_pow2 = (n_blks & (n_blks - 1)) == 0
    try:
        with torch.cuda.device(pair.device):
            oq = torch.empty((m, f_dim), dtype=torch.int8, device=pair.device)
            os_ = torch.empty((m,), dtype=torch.float32, device=pair.device)
            if is_pow2 and f_dim <= 4096:
                _swiglu7_rot256_quant_int8_1pass_kernel[(m,)](
                    pair, oq, os_, F_DIM=f_dim, N_BLKS=n_blks, num_warps=2 if f_dim <= 2048 else 4,
                )
            else:
                _swiglu7_rot256_quant_int8_kernel[(m,)](
                    pair, _h16_fp32(pair.device), oq, os_, F_DIM=f_dim, N_BLKS=n_blks, num_warps=4,
                )
        return oq, os_
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(pair.device)
        log.warning("MAGI-2 swiglu7_rot256_quant_int8 unavailable on %s, falling back: %s", pair.device, exc)
        return None


def grouped_mm_int8_w8a8_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    wscale: torch.Tensor,
    groups,
) -> Optional[torch.Tensor]:
    """True W8A8 INT8xINT8 grouped GEMM taking pre-quantized (xq [M, K] int8, xs [M] fp32)."""
    if (
        not xq.is_cuda
        or not can_use_int8_tensor_cores(xq.device)
        or xq.dtype != torch.int8
        or xs.dtype != torch.float32
        or wq.dtype != torch.int8
        or wscale.dtype != torch.float32
        or not (xq.is_contiguous() and xs.is_contiguous() and wq.is_contiguous() and wscale.is_contiguous())
    ):
        return None
    _, n, k = wq.shape
    if n % 64 != 0 or k % 64 != 0 or not xq.shape[0]:
        return None
    grp = prepare_tile_groups(groups)
    try:
        m_rows = xq.shape[0]
        cc_major = torch.cuda.get_device_capability(xq.device)[0]
        if cc_major >= 12 and n % 128 == 0 and grp.bm >= 64:
            # Blackwell sm_120 (RTX 5070/5080/5090) optimal INT8 TC tile.
            bm, bn = 128, 128
        elif n <= 512:
            bm = 128 if grp.bm >= 64 else 64
            bn = 64
        else:
            bm = 64 if grp.bm >= 64 else 32
            bn = 128 if n % 128 == 0 else 64
        bk = 64
        with torch.cuda.device(xq.device):
            tab = grp.device_table(xq.device, bm=bm)
            num_tiles = int(tab.shape[0])
            if num_tiles == 0:
                return torch.empty((0, n), dtype=torch.bfloat16, device=xq.device)
            out = torch.empty((m_rows, n), dtype=torch.bfloat16, device=xq.device)
            _grouped_w8a8_int8_kernel[(num_tiles * (n // bn),)](
                xq, xs, wq, wscale.reshape(-1), out, tab, num_tiles, n, k, bm, bn, bk, 8,
                num_warps=4, num_stages=3,
            )
        return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_int8_tc.add(xq.device)
        log.warning("MAGI-2 W8A8 INT8 grouped GEMM unavailable on %s, falling back: %s", xq.device, exc)
        return None


def grouped_mm_int8_w8a8(
    x: torch.Tensor,
    wq: torch.Tensor,
    wscale: torch.Tensor,
    groups,
) -> Optional[torch.Tensor]:
    """True W8A8 INT8xINT8 Tensor Core grouped GEMM for BF16 activations."""
    if (
        not x.is_cuda
        or not can_use_int8_tensor_cores(x.device)
        or x.dtype != torch.bfloat16
        or wq.dtype != torch.int8
        or wscale.dtype != torch.float32
        or not (x.is_contiguous() and wq.is_contiguous())
    ):
        return None
    _, n, k = wq.shape
    if n % 64 != 0 or k % 64 != 0 or not x.shape[0]:
        return None
    try:
        m_rows = x.shape[0]
        xq = torch.empty_like(x, dtype=torch.int8)
        xs = torch.empty((m_rows,), dtype=torch.float32, device=x.device)
        with torch.cuda.device(x.device):
            if k <= 2048:
                bk_q = triton.next_power_of_2(k)
                _quant_rows_int8_1pass_kernel[(m_rows,)](
                    x, xq, xs, m_rows, K=k, BLOCK_K=bk_q, num_warps=8 if bk_q >= 2048 else 4,
                )
            else:
                _quant_rows_int8_kernel[(m_rows,)](
                    x, xq, xs, m_rows, K=k, BLOCK_K=1024, num_warps=4,
                )
        return grouped_mm_int8_w8a8_prequant(xq, xs, wq, wscale, groups)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_int8_tc.add(x.device)
        log.warning("MAGI-2 W8A8 INT8 quant+GEMM unavailable on %s, falling back: %s", x.device, exc)
        return None


def fused_swiglu53_gate_up_swiglu_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    gs_sub: list[torch.Tensor],
    groups,
) -> Optional[torch.Tensor]:
    """Zero-scratch fused 5+3 W_gate_up W8A8 grouped GEMM + SwiGLU7 epilogue -> [M, F] bf16."""
    if len(gs_sub) != 4 or not xq.is_cuda:
        return None
    if not can_use_int8_tensor_cores(xq.device) or xq.device in _failed_swiglu535:
        return None
    packed, scales, lut5, lut3 = gs_sub
    if (
        xq.ndim != 2 or xs.ndim != 1
        or xq.dtype != torch.int8 or xs.dtype != torch.float32
        or xs.device != xq.device or xs.shape[0] != xq.shape[0]
        or packed.ndim != 3 or packed.dtype != torch.uint8
        or scales.dtype != torch.float32 or lut5.dtype != torch.int8 or lut3.dtype != torch.int8
    ):
        return None
    m, k_dim = xq.shape
    _, f_dim, wk = packed.shape
    if (
        m == 0 or wk != k_dim or k_dim % 64 != 0 or f_dim % 64 != 0
        or lut3.data_ptr() % 4 != 0
        or not (xq.is_contiguous() and xs.is_contiguous())
        or not (packed.is_contiguous() and scales.is_contiguous() and lut5.is_contiguous() and lut3.is_contiguous())
    ):
        return None
    grp = prepare_tile_groups(groups)
    try:
        with torch.cuda.device(xq.device):
            active_e = max(1, sum(1 for c in grp.counts if c > 0))
            avg_m = m / active_e
            bm = 128 if avg_m >= 96 else (64 if avg_m >= 48 else 32)
            bn, bk = 64, 64
            tab = grp.device_table(xq.device, bm=bm)
            num_tiles = int(tab.shape[0])
            if num_tiles == 0:
                return torch.empty((0, f_dim), dtype=torch.bfloat16, device=xq.device)
            out = torch.empty((m, f_dim), dtype=torch.bfloat16, device=xq.device)
            _fused_swiglu53_w8a8_grouped_kernel[(num_tiles * (f_dim // bn),)](
                xq, xs, packed, scales, lut5, lut3, out, tab, num_tiles,
                f_dim, k_dim, bm, bn, bk, 4, num_warps=4, num_stages=3,
            )
            return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(xq.device)
        log.warning("MAGI-2 fused SwiGLU-535 kernel unavailable on %s, falling back: %s", xq.device, exc)
        return None


def fused_swiglu53_gate_up_swiglu(
    x_bf16: torch.Tensor,
    gs_sub: list[torch.Tensor],
    groups,
) -> Optional[torch.Tensor]:
    """Zero-scratch fused 5+3 W_gate_up W8A8 grouped GEMM + SwiGLU7 epilogue for BF16 input."""
    if len(gs_sub) != 4 or not x_bf16.is_cuda or not can_use_int8_tensor_cores(x_bf16.device):
        return None
    if x_bf16.device in _failed_swiglu535 or x_bf16.dtype != torch.bfloat16 or not x_bf16.is_contiguous():
        return None
    m, k_dim = x_bf16.shape
    if m == 0 or k_dim % 64 != 0:
        return None
    try:
        with torch.cuda.device(x_bf16.device):
            xq = torch.empty((m, k_dim), dtype=torch.int8, device=x_bf16.device)
            xs = torch.empty((m,), dtype=torch.float32, device=x_bf16.device)
            if k_dim <= 2048:
                bk_q = triton.next_power_of_2(k_dim)
                _quant_rows_int8_1pass_kernel[(m,)](x_bf16, xq, xs, m, K=k_dim, BLOCK_K=bk_q, num_warps=4)
            else:
                _quant_rows_int8_kernel[(m,)](x_bf16, xq, xs, m, K=k_dim, BLOCK_K=1024, num_warps=4)
        return fused_swiglu53_gate_up_swiglu_prequant(xq, xs, gs_sub, groups)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(x_bf16.device)
        log.warning("MAGI-2 fused SwiGLU-535 quant+GEMM unavailable on %s, falling back: %s", x_bf16.device, exc)
        return None

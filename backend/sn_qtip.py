"""Inference-only runtime & zero-spill Triton INT8 Tensor Core kernels for Super-Neuron QTIP-L12 (`sn_qtip_l12`).

Supports both:
  - ``MAGI-2-SN-QTIP-LDLQ-258`` (~144.8 GiB, 2.31 bpp routed, Hessian-calibrated LDLQ)
  - ``MAGI-2-SN-QTIP-282`` (~177.2 GiB, 2.61 bpp routed, data-free GPU Viterbi)

Handles all 3 Super-Neuron layer clusters (Cluster A ``F_active=1536``, Cluster B/C
``F_active=2048``) with:
  - Universal deterministic 12-bit bitshift trellis codebooks (``L=12``, 4096 states,
    zero per-layer codebook storage, circular tail-biting 256-element blocks).
  - Branchless O(1) parallel Triton & PyTorch unpackers (``uint8 -> int8`` and exact BF16).
  - Zero-spill single-loop multi-tier W8A8 INT8 Tensor Core ``W_down`` grouped GEMM
    (eliminating the 642-spill ``BM=128, BN=128, num_warps=4`` regression on ``sm_120``!).
  - Single-pass Radix-4 ConvRot-256 + per-tier INT8 activation quantization (both standalone
    and fused with clamped SwiGLU7).
  - Zero-scratch fused ``W_gate_up + SwiGLU7`` register-dequant kernel for tiny token batches.
  - Automatic ``can_use_int8_tensor_cores(device)`` gating (so ``sm_103`` B300, CPU, and
    ``MAGI2_INT8_TC=0`` cleanly fall back to exact BF16).
"""
from __future__ import annotations

import json
import logging
import math
import os
from functools import lru_cache
from typing import Any, Optional

import torch

from .swiglu535 import (
    can_use_int8_tensor_cores,
    grouped_mm_int8_w8a8_prequant,
    prepare_tile_groups,
)

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except (ImportError, OSError, RuntimeError):
    triton = None

if triton is not None:
    from .swiglu535 import _quant_rows_int8_1pass_kernel, _quant_rows_int8_kernel

# =============================================================================
# Core QTIP-L12 Constants & Universal Deterministic Codebooks
# =============================================================================

QTIP_L: int = 12
QTIP_N_STATES: int = 1 << QTIP_L  # 4096
QTIP_STATE_MASK: int = QTIP_N_STATES - 1  # 0xFFF
QTIP_BLOCK_SIZE: int = 256
QTIP_SUPPORTED_RATES: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5)

SUPER_NEURON_CLUSTERS: dict[str, dict[str, Any]] = {
    "A": {
        "cluster": "A",
        "label": "pruned",
        "f_active": 1536,
        "tier_widths": (1024, 512),
        "tier_rates_gate": (3.5, 2.5),
        "tier_rates_up": (3.0, 2.0),
        "tier_rates_down": (3.5, 2.5),
    },
    "B": {
        "cluster": "B",
        "label": "moderate",
        "f_active": 2048,
        "tier_widths": (1024, 512, 512),
        "tier_rates_gate": (3.5, 2.5, 2.0),
        "tier_rates_up": (3.0, 2.0, 1.5),
        "tier_rates_down": (3.5, 2.5, 2.0),
    },
    "C": {
        "cluster": "C",
        "label": "dense",
        "f_active": 2048,
        "tier_widths": (1024, 512, 512),
        "tier_rates_gate": (3.5, 3.5, 3.0),
        "tier_rates_up": (3.0, 2.5, 2.5),
        "tier_rates_down": (3.5, 3.5, 3.0),
    },
}

_failed_sn_qtip: set[torch.device] = set()


def _canonical_rate(rate: float) -> float:
    r = round(float(rate) * 2.0) / 2.0
    if r not in QTIP_SUPPORTED_RATES:
        raise ValueError(f"Unsupported QTIP rate {rate}; expected one of {QTIP_SUPPORTED_RATES}")
    return r


def rate_params(rate: float) -> tuple[int, int, int, int]:
    """Return ``(V, k_bits, n_bits_per_256blk, n_u32_per_256blk)`` for a supported rate."""
    r = _canonical_rate(rate)
    v = 1 if abs(r - round(r)) < 1e-6 else 2
    k_bits = int(round(r * v))
    n_bits = int(round(QTIP_BLOCK_SIZE * r))
    assert n_bits % 32 == 0 and (QTIP_BLOCK_SIZE // v) * k_bits == n_bits
    return v, k_bits, n_bits, n_bits // 32


def block_bytes_for_rate(rate: float) -> int:
    """Exact packed byte count for one 256-element QTIP-L12 block (always a multiple of 16 bytes)."""
    _, _, _, n_u32 = rate_params(rate)
    return n_u32 * 4


def _make_bijection_perm(L: int, seed: int) -> torch.Tensor:
    """Deterministic 6-round invertible ARX/XOR-shift bijection on ``[0, 2^L)``."""
    n = 1 << L
    mask = n - 1
    x = torch.arange(n, dtype=torch.int64) ^ (seed & mask)
    rounds = (
        (0x9E3779B1, 0x12345678 + seed * 17, L // 2),
        (0x85EBCA6B, 0x9ABCDEF0 + seed * 31, (L + 1) // 2),
        (0xC2B2AE35, 0x55AA55AA + seed * 47, L // 2),
        (0x27D4EB2D, 0x3C3C3C3C + seed * 61, (L - 1) // 2),
        (0x165667B1, 0x71717171 + seed * 73, L // 2),
        (0x9E3779B9, 0x0F0F0F0F + seed * 89, (L + 1) // 2),
    )
    for mul, add, sh in rounds:
        x = (x * mul + add) & mask
        x = x ^ (x >> sh)
    return x


def _build_universal_luts() -> tuple[torch.Tensor, float, torch.Tensor, float]:
    """Construct the exact universal deterministic QTIP-L12 INT8 LUTs and global scales."""
    n = QTIP_N_STATES
    u1d = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    q1d = torch.erfinv(2.0 * u1d - 1.0) * math.sqrt(2.0)
    lut1_f = q1d[_make_bijection_perm(QTIP_L, seed=1)].float()
    scale1 = float(lut1_f.abs().max().item()) / 127.0
    lut1_i8 = torch.round(lut1_f / scale1).clamp(-127, 127).to(torch.int8).contiguous()

    g = 1.32471795724474602596
    a1, a2 = 1.0 / g, 1.0 / (g * g)
    idx = torch.arange(n, dtype=torch.float64) + 1.0
    eps = 0.5 / n
    u1 = ((0.5 + a1 * idx) % 1.0) * (1.0 - 2.0 * eps) + eps
    u2 = ((0.5 + a2 * idx) % 1.0) * (1.0 - 2.0 * eps) + eps
    pts2d = torch.stack(
        [
            torch.erfinv(2.0 * u1 - 1.0) * math.sqrt(2.0),
            torch.erfinv(2.0 * u2 - 1.0) * math.sqrt(2.0),
        ],
        dim=-1,
    )
    lut2_f = pts2d[_make_bijection_perm(QTIP_L, seed=4)].float()
    scale2 = float(lut2_f.abs().max().item()) / 127.0
    lut2_i8 = torch.round(lut2_f / scale2).clamp(-127, 127).to(torch.int8).contiguous()
    return lut1_i8, scale1, lut2_i8, scale2


QTIP_LUT_V1_I8, QTIP_SCALE_V1, QTIP_LUT_V2_I8, QTIP_SCALE_V2 = _build_universal_luts()


@lru_cache(maxsize=16)
def get_qtip_luts(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached contiguous ``(lut_v1_i8 [4096], lut_v2_i8 [4096, 2])`` on ``device``."""
    dev = torch.device(device)
    return QTIP_LUT_V1_I8.to(dev).contiguous(), QTIP_LUT_V2_I8.to(dev).contiguous()


def build_sn_qtip_specs(
    cluster_name: str,
    num_experts: int,
    *,
    d_model: int = 512,
    f_full: int = 2048,
    quant_method: str = "sn_qtip_l12_viterbi",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build exact canonical ``.comfy_quant`` metadata dicts for ``(W_gate_up, W_down)``."""
    if cluster_name not in SUPER_NEURON_CLUSTERS:
        raise ValueError(f"Unknown cluster {cluster_name!r}; expected one of 'A', 'B', 'C'")
    cfg = SUPER_NEURON_CLUSTERS[cluster_name]
    tier_widths = list(cfg["tier_widths"])
    rates_g = list(cfg["tier_rates_gate"])
    rates_u = list(cfg["tier_rates_up"])
    rates_d = list(cfg["tier_rates_down"])
    f_active = int(cfg["f_active"])
    assert sum(tier_widths) == f_active
    assert d_model % QTIP_BLOCK_SIZE == 0

    n_blks_d = d_model // QTIP_BLOCK_SIZE
    row_bytes_g = [n_blks_d * block_bytes_for_rate(r) for r in rates_g]
    row_bytes_u = [n_blks_d * block_bytes_for_rate(r) for r in rates_u]
    row_bytes_d = [(w // QTIP_BLOCK_SIZE) * block_bytes_for_rate(r) for w, r in zip(tier_widths, rates_d)]

    off = 0
    tier_offsets_g: list[int] = []
    for w, rb in zip(tier_widths, row_bytes_g):
        tier_offsets_g.append(off)
        off += w * rb
    tier_offsets_u: list[int] = []
    for w, rb in zip(tier_widths, row_bytes_u):
        tier_offsets_u.append(off)
        off += w * rb
    total_gu_bytes = off

    off_d = 0
    tier_offsets_d: list[int] = []
    for rb in row_bytes_d:
        tier_offsets_d.append(off_d)
        off_d += d_model * rb
    total_dn_bytes = off_d

    common = {
        "format": "sn_qtip_l12",
        "L": QTIP_L,
        "block_size": QTIP_BLOCK_SIZE,
        "tail_biting": True,
        "convrot": True,
        "convrot_groupsize": QTIP_BLOCK_SIZE,
        "cluster": cluster_name,
        "f_full": int(f_full),
        "f_active": f_active,
        "num_experts": int(num_experts),
        "tier_widths": tier_widths,
        "tier_rates_gate": rates_g,
        "tier_rates_up": rates_u,
        "tier_rates_down": rates_d,
        "codebook_scale_v1": QTIP_SCALE_V1,
        "codebook_scale_v2": QTIP_SCALE_V2,
        "quant_method": quant_method,
    }
    gu_spec = {
        **common,
        "role": "gate_up",
        "k_dim": int(d_model),
        "tier_offsets_gate": tier_offsets_g,
        "tier_offsets_up": tier_offsets_u,
        "row_bytes_gate": row_bytes_g,
        "row_bytes_up": row_bytes_u,
        "bytes_per_expert": total_gu_bytes,
    }
    dn_spec = {
        **common,
        "role": "down",
        "n_dim": int(d_model),
        "tier_offsets_down": tier_offsets_d,
        "row_bytes_down": row_bytes_d,
        "bytes_per_expert": total_dn_bytes,
    }
    return gu_spec, dn_spec


def encode_comfy_quant_spec(spec: dict[str, Any]) -> torch.Tensor:
    """Serialize ``.comfy_quant`` JSON spec to uint8 tensor."""
    return torch.tensor(list(json.dumps(spec, separators=(",", ":")).encode("utf-8")), dtype=torch.uint8)


def decode_comfy_quant_spec(raw: torch.Tensor | bytes | dict[str, Any]) -> dict[str, Any]:
    """Deserialize ``.comfy_quant`` tensor/bytes/dict to a Python dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, torch.Tensor):
        raw = bytes(raw.cpu().tolist())
    return json.loads(raw.decode("utf-8"))


def should_use_fused_sn_qtip_gate_up(groups, *, mode: str = "auto") -> bool:
    """Choose between zero-scratch fused register-dequant (small M) and 2-step unpack+W8A8."""
    mode_eff = mode
    if mode_eff == "auto":
        env_m = os.environ.get("MAGI2_SN_QTIP_MODE", "auto").strip().lower()
        if env_m in ("fused", "2step"):
            mode_eff = env_m
    if mode_eff == "fused":
        return True
    if mode_eff == "2step":
        return False
    grp = prepare_tile_groups(groups)
    active_e = max(1, sum(1 for c in grp.counts if c > 0))
    return (grp.rows / active_e) <= 16


# =============================================================================
# Triton Inference Kernels
# =============================================================================

if triton is not None:
    @triton.jit
    def _unpack_qtip_to_int8_kernel(
        Words_ptr,
        Lut_ptr,
        Out_ptr,
        B_TOTAL,
        L: tl.constexpr,
        K_BITS: tl.constexpr,
        V: tl.constexpr,
        N_U32: tl.constexpr,
        N_BITS: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        b_offs = tl.program_id(0).to(tl.int64) * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < B_TOTAL
        STEPS: tl.constexpr = 256 // V
        t_offs = tl.arange(0, STEPS)

        raw_start = (t_offs + 1) * K_BITS - L
        bit_start = tl.where(raw_start < 0, raw_start + N_BITS, raw_start)
        w0 = bit_start >> 5
        w1 = tl.where(w0 + 1 < N_U32, w0 + 1, 0)

        base = Words_ptr + b_offs[:, None] * N_U32
        lo = tl.load(base + w0[None, :], mask=b_mask[:, None], other=0, eviction_policy="evict_first")
        hi = tl.load(base + w1[None, :], mask=b_mask[:, None], other=0, eviction_policy="evict_first")
        rem32 = (bit_start & 31).to(tl.uint32)
        inv_rem = (32 - rem32) & 31
        hi_part = tl.where(rem32[None, :] == 0, tl.zeros_like(hi), hi << inv_rem[None, :])
        state = (((lo >> rem32[None, :]) | hi_part) & ((1 << L) - 1)).to(tl.int32)

        if V == 1:
            vals = tl.load(Lut_ptr + state, eviction_policy="evict_last")
            tl.store(Out_ptr + b_offs[:, None] * 256 + t_offs[None, :], vals, mask=b_mask[:, None])
        else:
            p16 = Lut_ptr.to(tl.pointer_type(tl.uint16))
            pair = tl.load(p16 + state, eviction_policy="evict_last").to(tl.uint32)
            q0 = (pair & 0xFF).to(tl.int8)
            q1 = ((pair >> 8) & 0xFF).to(tl.int8)
            packed_256 = tl.reshape(tl.join(q0, q1), (BLOCK_B, 256))
            c_offs = tl.arange(0, 256)
            tl.store(Out_ptr + b_offs[:, None] * 256 + c_offs[None, :], packed_256, mask=b_mask[:, None])

    @triton.jit
    def _unpack_qtip_bank_tier_kernel(
        Bank_ptr,
        Lut_ptr,
        Out_ptr,
        E_COUNT,
        BANK_BYTES: tl.constexpr,
        TIER_BYTE_OFF: tl.constexpr,
        TIER_ROWS: tl.constexpr,
        N_BLKS_PER_ROW: tl.constexpr,
        OUT_ROWS: tl.constexpr,
        OUT_COLS: tl.constexpr,
        OUT_ROW_START: tl.constexpr,
        OUT_COL_START: tl.constexpr,
        L: tl.constexpr,
        K_BITS: tl.constexpr,
        V: tl.constexpr,
        N_U32: tl.constexpr,
        N_BITS: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Directly unpack one tier from packed expert bank ``[E, BANK_BYTES]`` into ``[E, OUT_ROWS, OUT_COLS]`` int8."""
        pid = tl.program_id(0).to(tl.int64)
        total_blocks = E_COUNT * TIER_ROWS * N_BLKS_PER_ROW
        lin = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        b_mask = lin < total_blocks

        blk_in_row = lin % N_BLKS_PER_ROW
        rem_r = lin // N_BLKS_PER_ROW
        row_in_tier = rem_r % TIER_ROWS
        e = rem_r // TIER_ROWS

        STEPS: tl.constexpr = 256 // V
        t_offs = tl.arange(0, STEPS)
        raw_start = (t_offs + 1) * K_BITS - L
        bit_start = tl.where(raw_start < 0, raw_start + N_BITS, raw_start)
        w0 = bit_start >> 5
        w1 = tl.where(w0 + 1 < N_U32, w0 + 1, 0)

        row_u32 = N_BLKS_PER_ROW * N_U32
        bank_u32 = Bank_ptr.to(tl.pointer_type(tl.uint32))
        u32_base = (
            e * (BANK_BYTES // 4)
            + (TIER_BYTE_OFF // 4)
            + row_in_tier * row_u32
            + blk_in_row * N_U32
        )
        lo = tl.load(bank_u32 + u32_base[:, None] + w0[None, :], mask=b_mask[:, None], other=0, eviction_policy="evict_first")
        hi = tl.load(bank_u32 + u32_base[:, None] + w1[None, :], mask=b_mask[:, None], other=0, eviction_policy="evict_first")
        rem32 = (bit_start & 31).to(tl.uint32)
        inv_rem = (32 - rem32) & 31
        hi_part = tl.where(rem32[None, :] == 0, tl.zeros_like(hi), hi << inv_rem[None, :])
        state = (((lo >> rem32[None, :]) | hi_part) & ((1 << L) - 1)).to(tl.int32)

        out_base = (
            e * (OUT_ROWS * OUT_COLS)
            + (OUT_ROW_START + row_in_tier) * OUT_COLS
            + (OUT_COL_START + blk_in_row * 256)
        )
        if V == 1:
            vals = tl.load(Lut_ptr + state, eviction_policy="evict_last")
            tl.store(Out_ptr + out_base[:, None] + t_offs[None, :], vals, mask=b_mask[:, None])
        else:
            p16 = Lut_ptr.to(tl.pointer_type(tl.uint16))
            pair = tl.load(p16 + state, eviction_policy="evict_last").to(tl.uint32)
            q0 = (pair & 0xFF).to(tl.int8)
            q1 = ((pair >> 8) & 0xFF).to(tl.int8)
            packed_256 = tl.reshape(tl.join(q0, q1), (BLOCK_R, 256))
            c_offs = tl.arange(0, 256)
            tl.store(Out_ptr + out_base[:, None] + c_offs[None, :], packed_256, mask=b_mask[:, None])

    @triton.jit
    def _decode_tile_64(
        words_row_ptr,
        lut_ptr,
        sub_blk,
        L: tl.constexpr,
        K_BITS: tl.constexpr,
        V: tl.constexpr,
        N_U32: tl.constexpr,
        N_BITS: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Decode a ``[BN, 64]`` int8 weight tile directly into registers via 32-bit O(1) funnel shift + L1 LUT."""
        if V == 1:
            t_offs = sub_blk * 64 + tl.arange(0, 64)
            raw_start = (t_offs + 1) * K_BITS - L
            bit_start = tl.where(raw_start < 0, raw_start + N_BITS, raw_start)
            w0 = bit_start >> 5
            w1 = tl.where(w0 + 1 < N_U32, w0 + 1, 0)
            rem32 = (bit_start & 31).to(tl.uint32)
            inv_rem = (32 - rem32) & 31
            lo = tl.load(words_row_ptr[:, None] + w0[None, :], eviction_policy="evict_first")
            hi = tl.load(words_row_ptr[:, None] + w1[None, :], eviction_policy="evict_first")
            hi_part = tl.where(rem32[None, :] == 0, tl.zeros_like(hi), hi << inv_rem[None, :])
            state = (((lo >> rem32[None, :]) | hi_part) & ((1 << L) - 1)).to(tl.int32)
            return tl.load(lut_ptr + state, eviction_policy="evict_last")
        else:
            t_offs = sub_blk * 32 + tl.arange(0, 32)
            raw_start = (t_offs + 1) * K_BITS - L
            bit_start = tl.where(raw_start < 0, raw_start + N_BITS, raw_start)
            w0 = bit_start >> 5
            w1 = tl.where(w0 + 1 < N_U32, w0 + 1, 0)
            rem32 = (bit_start & 31).to(tl.uint32)
            inv_rem = (32 - rem32) & 31
            lo = tl.load(words_row_ptr[:, None] + w0[None, :], eviction_policy="evict_first")
            hi = tl.load(words_row_ptr[:, None] + w1[None, :], eviction_policy="evict_first")
            hi_part = tl.where(rem32[None, :] == 0, tl.zeros_like(hi), hi << inv_rem[None, :])
            state = (((lo >> rem32[None, :]) | hi_part) & ((1 << L) - 1)).to(tl.int32)
            p16 = lut_ptr.to(tl.pointer_type(tl.uint16))
            pair = tl.load(p16 + state, eviction_policy="evict_last").to(tl.uint32)
            q0 = (pair & 0xFF).to(tl.int8)
            q1 = ((pair >> 8) & 0xFF).to(tl.int8)
            return tl.reshape(tl.join(q0, q1), (BN, 64))

    @triton.jit
    def _fused_sn_qtip_gate_up_tier_w8a8_kernel(
        Xq_ptr,
        Xs_ptr,
        Bank_ptr,
        Wscale_ptr,
        LutG_ptr,
        LutU_ptr,
        Out_ptr,
        Tiles_ptr,
        num_tiles,
        F_ACTIVE: tl.constexpr,
        TIER_COL_START: tl.constexpr,
        TIER_WIDTH: tl.constexpr,
        K_DIM: tl.constexpr,
        BANK_BYTES: tl.constexpr,
        OFF_G_BYTES: tl.constexpr,
        OFF_U_BYTES: tl.constexpr,
        L: tl.constexpr,
        VG: tl.constexpr,
        KG_BITS: tl.constexpr,
        NU32_G: tl.constexpr,
        NBITS_G: tl.constexpr,
        VU: tl.constexpr,
        KU_BITS: tl.constexpr,
        NU32_U: tl.constexpr,
        NBITS_U: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Zero-scratch fused QTIP-L12 W_gate + W_up W8A8 grouped GEMM + clamped SwiGLU7 for one tier."""
        pid = tl.program_id(0)
        n_blocks = TIER_WIDTH // BN
        group_size = GROUP_M * n_blocks
        group_id = pid // group_size
        first_tile = group_id * GROUP_M
        group_m = tl.minimum(num_tiles - first_tile, GROUP_M)
        in_group = pid % group_size
        tile = first_tile + (in_group % group_m)
        col_local = (in_group // group_m) * BN + tl.arange(0, BN)
        col_global = TIER_COL_START + col_local

        start = tl.load(Tiles_ptr + tile * 3)
        end = tl.load(Tiles_ptr + tile * 3 + 1)
        expert = tl.load(Tiles_ptr + tile * 3 + 2).to(tl.int64)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, 64)

        N_BLKS_K: tl.constexpr = K_DIM // 256
        bank_u32 = Bank_ptr.to(tl.pointer_type(tl.uint32))
        e_u32 = expert * (BANK_BYTES // 4)
        g_row_base = bank_u32 + e_u32 + (OFF_G_BYTES // 4) + col_local * (N_BLKS_K * NU32_G)
        u_row_base = bank_u32 + e_u32 + (OFF_U_BYTES // 4) + col_local * (N_BLKS_K * NU32_U)

        acc_g = tl.zeros((BM, BN), dtype=tl.int32)
        acc_u = tl.zeros((BM, BN), dtype=tl.int32)

        for blk in tl.static_range(N_BLKS_K):
            g_blk_ptr = g_row_base + blk * NU32_G
            u_blk_ptr = u_row_base + blk * NU32_U
            for sub in tl.static_range(4):
                k_off = kk[None, :] + (blk * 256 + sub * 64)
                a = tl.load(Xq_ptr + row[:, None] * K_DIM + k_off, mask=row[:, None] < end, other=0)
                bg = _decode_tile_64(g_blk_ptr, LutG_ptr, sub, L, KG_BITS, VG, NU32_G, NBITS_G, BN)
                bu = _decode_tile_64(u_blk_ptr, LutU_ptr, sub, L, KU_BITS, VU, NU32_U, NBITS_U, BN)
                acc_g = tl.dot(a, tl.trans(bg), acc_g, out_dtype=tl.int32)
                acc_u = tl.dot(a, tl.trans(bu), acc_u, out_dtype=tl.int32)

        xs = tl.load(Xs_ptr + row, mask=row < end, other=0.0)
        s_base = Wscale_ptr + expert * (2 * F_ACTIVE)
        sg = tl.load(s_base + col_global)
        su = tl.load(s_base + F_ACTIVE + col_global)

        gate = acc_g.to(tl.float32) * (xs[:, None] * sg[None, :])
        up = acc_u.to(tl.float32) * (xs[:, None] * su[None, :])
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        h = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(Out_ptr + row[:, None] * F_ACTIVE + col_global[None, :], h.to(tl.bfloat16), mask=row[:, None] < end)

    @triton.jit
    def _h4_convrot_step(x, N_BLKS: tl.constexpr):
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
    def _rotate256_quant_int8_tier_kernel(
        X_ptr,
        OutQ_ptr,
        OutS_ptr,
        F_ACTIVE: tl.constexpr,
        N_TIERS: tl.constexpr,
        TIER_IDX: tl.constexpr,
        COL_START: tl.constexpr,
        TIER_W: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        """1-pass register-resident Radix-4 ConvRot-256 + per-row INT8 quant for one pow2 tier."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, TIER_W)
        h = tl.load(X_ptr + row * F_ACTIVE + COL_START + offs).to(tl.float32)

        x = tl.reshape(h, (N_BLKS, 64, 4))
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        rot = tl.reshape(x, (TIER_W,))

        amax = tl.max(tl.abs(rot))
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(rot * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(OutS_ptr + row * N_TIERS + TIER_IDX, scale)
        tl.store(OutQ_ptr + row * F_ACTIVE + COL_START + offs, q)

    @triton.jit
    def _swiglu7_rot256_quant_int8_tier_kernel(
        Pair_ptr,
        OutQ_ptr,
        OutS_ptr,
        F_ACTIVE: tl.constexpr,
        N_TIERS: tl.constexpr,
        TIER_IDX: tl.constexpr,
        COL_START: tl.constexpr,
        TIER_W: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        """1-pass fused SwiGLU7 + Radix-4 ConvRot-256 + per-tier INT8 quant (zero intermediate BF16)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, TIER_W)
        p_base = row * (2 * F_ACTIVE) + COL_START
        g = tl.load(Pair_ptr + p_base + offs).to(tl.float32)
        u = tl.load(Pair_ptr + p_base + F_ACTIVE + offs).to(tl.float32)
        g = tl.minimum(g, 7.0)
        u = tl.clamp(u, -7.0, 7.0)
        h = g * tl.sigmoid(1.702 * g) * (u + 1.0)

        x = tl.reshape(h, (N_BLKS, 64, 4))
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        rot = tl.reshape(x, (TIER_W,))

        amax = tl.max(tl.abs(rot))
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(rot * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(OutS_ptr + row * N_TIERS + TIER_IDX, scale)
        tl.store(OutQ_ptr + row * F_ACTIVE + COL_START + offs, q)

    @triton.jit
    def _grouped_w8a8_multitier_down_kernel(
        Xq_ptr,
        Xs_ptr,
        Wq_ptr,
        Ws_ptr,
        Y_ptr,
        Tiles_ptr,
        num_tiles,
        N_DIM: tl.constexpr,
        F_ACTIVE: tl.constexpr,
        N_TIERS: tl.constexpr,
        XS_PER_TIER: tl.constexpr,
        W0: tl.constexpr,
        W1: tl.constexpr,
        W2: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Zero-spill single-loop multi-tier INT8 TC W_down grouped GEMM with exact per-tier scales.

        Reuses a single software-pipelined inner loop across all tiers so register usage stays
        well under the 255-register ceiling (`n_spills == 0` across Ampere/Ada/Hopper/Blackwell).
        """
        pid = tl.program_id(0)
        n_blocks = N_DIM // BN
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

        w_base = Wq_ptr + expert * (N_DIM * F_ACTIVE)
        ws_base = Ws_ptr + expert * (N_TIERS * N_DIM)
        xs_stride = N_TIERS if XS_PER_TIER else 1

        out_f = tl.zeros((BM, BN), dtype=tl.float32)
        for tier_idx in range(N_TIERS):
            k_start = tl.where(tier_idx == 0, 0, tl.where(tier_idx == 1, W0, W0 + W1))
            k_len = tl.where(tier_idx == 0, W0, tl.where(tier_idx == 1, W1, W2))
            acc = tl.zeros((BM, BN), dtype=tl.int32)
            for t in range(0, k_len, BK):
                k_off = kk[None, :] + (k_start + t)
                a = tl.load(Xq_ptr + row[:, None] * F_ACTIVE + k_off, mask=row[:, None] < end, other=0)
                b = tl.load(w_base + col[:, None] * F_ACTIVE + k_off)
                acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
            xs_off = tier_idx if XS_PER_TIER else 0
            xs = tl.load(Xs_ptr + row * xs_stride + xs_off, mask=row < end, other=0.0)
            ws = tl.load(ws_base + tier_idx * N_DIM + col)
            out_f += acc.to(tl.float32) * (xs[:, None] * ws[None, :])

        tl.store(Y_ptr + row[:, None] * N_DIM + col[None, :], out_f.to(tl.bfloat16), mask=row[:, None] < end)


# =============================================================================
# Portable O(1) Parallel PyTorch Decoder (CPU & Fallback)
# =============================================================================

@torch.no_grad()
def dequant_qtip_block_cpu(
    packed_bytes: torch.Tensor,
    rate: float,
    scales: Optional[torch.Tensor] = None,
    *,
    lut_v1: Optional[torch.Tensor] = None,
    lut_v2: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Vectorized O(1) parallel circular QTIP-L12 decoder on CPU (or any PyTorch device).

    Returns ``int8 [..., K]`` if ``scales is None``, else ``float32`` multiplied by ``scales``.
    """
    r = _canonical_rate(rate)
    v, k_bits, n_bits, n_u32 = rate_params(r)
    blk_bytes = n_u32 * 4
    steps = QTIP_BLOCK_SIZE // v
    if packed_bytes.dtype != torch.uint8 or packed_bytes.shape[-1] % blk_bytes != 0:
        raise ValueError(
            f"Expected uint8 tensor with last dim divisible by {blk_bytes}, "
            f"got {tuple(packed_bytes.shape)} {packed_bytes.dtype}"
        )

    dev = packed_bytes.device
    orig_prefix = packed_bytes.shape[:-1]
    n_blks_per_row = packed_bytes.shape[-1] // blk_bytes
    raw = packed_bytes.contiguous().reshape(-1, blk_bytes)
    words = raw.view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    t_offs = torch.arange(steps, device=dev, dtype=torch.int64)
    raw_start = (t_offs + 1) * k_bits - QTIP_L
    bit_start = torch.where(raw_start < 0, raw_start + n_bits, raw_start)
    w0 = bit_start >> 5
    w1 = torch.where(w0 + 1 < n_u32, w0 + 1, torch.zeros_like(w0))
    rem = bit_start & 31

    lo = words[:, w0]
    hi = words[:, w1]
    part_lo = lo >> rem.unsqueeze(0)
    part_hi = torch.where(rem.unsqueeze(0) > 0, hi << (32 - rem).unsqueeze(0), torch.zeros_like(hi))
    states = (part_lo | part_hi) & QTIP_STATE_MASK

    if v == 1:
        lut = (lut_v1 if lut_v1 is not None else get_qtip_luts(dev)[0]).to(dev)
        out_i8 = lut[states].reshape(*orig_prefix, n_blks_per_row * QTIP_BLOCK_SIZE).contiguous()
    else:
        lut = (lut_v2 if lut_v2 is not None else get_qtip_luts(dev)[1]).to(dev)
        out_i8 = lut[states].reshape(*orig_prefix, n_blks_per_row * QTIP_BLOCK_SIZE).contiguous()

    if scales is None:
        return out_i8
    return out_i8.float() * scales.to(dev).float().unsqueeze(-1)


# =============================================================================
# High-Speed Triton Unpackers & Inference Dispatchers
# =============================================================================

def unpack_qtip_to_int8_triton(
    packed_bytes: torch.Tensor,
    rate: float,
    *,
    lut_v1: Optional[torch.Tensor] = None,
    lut_v2: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Branchless O(1) parallel Triton decode: ``uint8 [..., (K//256)*blk_bytes] -> int8 [..., K]``."""
    r = _canonical_rate(rate)
    v, k_bits, n_bits, n_u32 = rate_params(r)
    blk_bytes = n_u32 * 4
    if (
        triton is None
        or not packed_bytes.is_cuda
        or torch.version.hip
        or packed_bytes.device in _failed_sn_qtip
        or packed_bytes.dtype != torch.uint8
        or not packed_bytes.is_contiguous()
        or packed_bytes.data_ptr() % 4 != 0
        or packed_bytes.shape[-1] % blk_bytes != 0
        or torch.cuda.get_device_capability(packed_bytes.device)[0] < 8
    ):
        return None

    dev = packed_bytes.device
    prefix = packed_bytes.shape[:-1]
    n_blks_per_row = packed_bytes.shape[-1] // blk_bytes
    b_tot = packed_bytes.numel() // blk_bytes
    if b_tot == 0:
        return torch.empty((*prefix, n_blks_per_row * QTIP_BLOCK_SIZE), dtype=torch.int8, device=dev)

    l1, l2 = get_qtip_luts(dev)
    lut_ptr = (lut_v1 if lut_v1 is not None else l1) if v == 1 else (lut_v2 if lut_v2 is not None else l2)
    lut_ptr = lut_ptr.to(dev).contiguous()
    if v == 2 and lut_ptr.data_ptr() % 2 != 0:
        return None

    words = packed_bytes.view(torch.uint32).reshape(b_tot, n_u32)
    out = torch.empty((b_tot, QTIP_BLOCK_SIZE), dtype=torch.int8, device=dev)
    block_b = 16 if v == 1 else 32
    try:
        with torch.cuda.device(dev):
            _unpack_qtip_to_int8_kernel[((b_tot + block_b - 1) // block_b,)](
                words, lut_ptr.view(-1), out, b_tot,
                QTIP_L, k_bits, v, n_u32, n_bits, block_b,
                num_warps=4,
            )
        return out.reshape(*prefix, n_blks_per_row * QTIP_BLOCK_SIZE)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_sn_qtip.add(dev)
        log.warning("MAGI-2 unpack_qtip_to_int8_triton failed on %s: %s", dev, exc)
        return None


def unpack_sn_qtip_gate_up_to_int8(
    data: list[torch.Tensor],
    spec: dict[str, Any],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Decode ``sn_qtip_l12`` W_gate_up bank -> ``(int8 [E, 2*F_active, K], fp32 [E, 2*F_active])``."""
    if len(data) != 4:
        return None
    bank, scales, lut_v1, lut_v2 = data
    dev = bank.device
    e = bank.shape[0]
    f_active = int(spec["f_active"])
    k_dim = int(spec["k_dim"])
    bank_bytes = int(spec["bytes_per_expert"])
    tier_widths = spec["tier_widths"]
    rates_g = spec["tier_rates_gate"]
    rates_u = spec["tier_rates_up"]
    off_g = spec["tier_offsets_gate"]
    off_u = spec["tier_offsets_up"]

    if e == 0:
        return torch.empty((0, 2 * f_active, k_dim), dtype=torch.int8, device=dev), scales

    can_triton = (
        triton is not None
        and bank.is_cuda
        and not torch.version.hip
        and dev not in _failed_sn_qtip
        and bank.dtype == torch.uint8
        and bank.is_contiguous()
        and bank.data_ptr() % 4 == 0
        and bank_bytes % 4 == 0
        and torch.cuda.get_device_capability(dev)[0] >= 8
    )

    out_q = torch.empty((e, 2 * f_active, k_dim), dtype=torch.int8, device=dev)
    n_blks_k = k_dim // QTIP_BLOCK_SIZE

    if can_triton:
        try:
            l1 = lut_v1.to(dev).contiguous()
            l2 = lut_v2.to(dev).contiguous().view(-1)
            with torch.cuda.device(dev):
                col_r = 0
                for t_idx, (tw, rg, ru) in enumerate(zip(tier_widths, rates_g, rates_u)):
                    vg, kg, nbg, nu32g = rate_params(rg)
                    block_r = 16 if vg == 1 else 32
                    tot_b = e * int(tw) * n_blks_k
                    _unpack_qtip_bank_tier_kernel[((tot_b + block_r - 1) // block_r,)](
                        bank, l1 if vg == 1 else l2, out_q, e,
                        bank_bytes, int(off_g[t_idx]), int(tw), n_blks_k,
                        2 * f_active, k_dim, col_r, 0,
                        QTIP_L, kg, vg, nu32g, nbg, block_r, num_warps=4,
                    )
                    vu, ku, nbu, nu32u = rate_params(ru)
                    block_r_u = 16 if vu == 1 else 32
                    _unpack_qtip_bank_tier_kernel[((tot_b + block_r_u - 1) // block_r_u,)](
                        bank, l1 if vu == 1 else l2, out_q, e,
                        bank_bytes, int(off_u[t_idx]), int(tw), n_blks_k,
                        2 * f_active, k_dim, f_active + col_r, 0,
                        QTIP_L, ku, vu, nu32u, nbu, block_r_u, num_warps=4,
                    )
                    col_r += int(tw)
            return out_q, scales
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_sn_qtip.add(dev)
            log.warning("MAGI-2 unpack_sn_qtip_gate_up_to_int8 Triton failed on %s: %s", dev, exc)

    col_r = 0
    for t_idx, (tw, rg, ru) in enumerate(zip(tier_widths, rates_g, rates_u)):
        tw = int(tw)
        rbg = int(spec["row_bytes_gate"][t_idx])
        rbu = int(spec["row_bytes_up"][t_idx])
        og = int(off_g[t_idx])
        ou = int(off_u[t_idx])
        pg = bank[:, og : og + tw * rbg].reshape(e, tw, rbg)
        pu = bank[:, ou : ou + tw * rbu].reshape(e, tw, rbu)
        out_q[:, col_r : col_r + tw, :] = dequant_qtip_block_cpu(pg, rg, lut_v1=lut_v1, lut_v2=lut_v2)
        out_q[:, f_active + col_r : f_active + col_r + tw, :] = dequant_qtip_block_cpu(pu, ru, lut_v1=lut_v1, lut_v2=lut_v2)
        col_r += tw
    return out_q, scales


def unpack_sn_qtip_down_to_int8(
    data: list[torch.Tensor],
    spec: dict[str, Any],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Decode ``sn_qtip_l12`` W_down bank -> ``(int8 [E, N, F_active], fp32 [E, n_tiers, N])``."""
    if len(data) != 4:
        return None
    bank, scales, lut_v1, lut_v2 = data
    dev = bank.device
    e = bank.shape[0]
    n_dim = int(spec["n_dim"])
    f_active = int(spec["f_active"])
    bank_bytes = int(spec["bytes_per_expert"])
    tier_widths = spec["tier_widths"]
    rates_d = spec["tier_rates_down"]
    off_d = spec["tier_offsets_down"]

    if e == 0:
        return torch.empty((0, n_dim, f_active), dtype=torch.int8, device=dev), scales

    can_triton = (
        triton is not None
        and bank.is_cuda
        and not torch.version.hip
        and dev not in _failed_sn_qtip
        and bank.dtype == torch.uint8
        and bank.is_contiguous()
        and bank.data_ptr() % 4 == 0
        and bank_bytes % 4 == 0
        and torch.cuda.get_device_capability(dev)[0] >= 8
    )

    out_q = torch.empty((e, n_dim, f_active), dtype=torch.int8, device=dev)

    if can_triton:
        try:
            l1 = lut_v1.to(dev).contiguous()
            l2 = lut_v2.to(dev).contiguous().view(-1)
            with torch.cuda.device(dev):
                col_c = 0
                for t_idx, (tw, rd) in enumerate(zip(tier_widths, rates_d)):
                    vd, kd, nbd, nu32d = rate_params(rd)
                    n_blks_t = int(tw) // QTIP_BLOCK_SIZE
                    block_r = 16 if vd == 1 else 32
                    tot_b = e * n_dim * n_blks_t
                    _unpack_qtip_bank_tier_kernel[((tot_b + block_r - 1) // block_r,)](
                        bank, l1 if vd == 1 else l2, out_q, e,
                        bank_bytes, int(off_d[t_idx]), n_dim, n_blks_t,
                        n_dim, f_active, 0, col_c,
                        QTIP_L, kd, vd, nu32d, nbd, block_r, num_warps=4,
                    )
                    col_c += int(tw)
            return out_q, scales
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_sn_qtip.add(dev)
            log.warning("MAGI-2 unpack_sn_qtip_down_to_int8 Triton failed on %s: %s", dev, exc)

    col_c = 0
    for t_idx, (tw, rd) in enumerate(zip(tier_widths, rates_d)):
        tw = int(tw)
        rbd = int(spec["row_bytes_down"][t_idx])
        od = int(off_d[t_idx])
        pd = bank[:, od : od + n_dim * rbd].reshape(e, n_dim, rbd)
        out_q[:, :, col_c : col_c + tw] = dequant_qtip_block_cpu(pd, rd, lut_v1=lut_v1, lut_v2=lut_v2)
        col_c += tw
    return out_q, scales


@torch.no_grad()
def dequant_sn_qtip_gate_up_bf16(data: list[torch.Tensor], spec: dict[str, Any]) -> torch.Tensor:
    """Exact BF16 dequantization of ``W_gate_up [E, 2*F_active, K]`` (CPU / B300 fallback)."""
    res = unpack_sn_qtip_gate_up_to_int8(data, spec)
    assert res is not None
    wq, ws = res
    return (wq.float() * ws.float().unsqueeze(-1)).to(torch.bfloat16)


@torch.no_grad()
def dequant_sn_qtip_down_bf16(data: list[torch.Tensor], spec: dict[str, Any]) -> torch.Tensor:
    """Exact BF16 dequantization of ``W_down [E, N, F_active]`` with independent per-tier scales."""
    res = unpack_sn_qtip_down_to_int8(data, spec)
    assert res is not None
    wq, ws = res
    out = torch.empty(wq.shape, dtype=torch.bfloat16, device=wq.device)
    col = 0
    for t_idx, tw in enumerate(spec["tier_widths"]):
        tw = int(tw)
        out[:, :, col : col + tw] = (
            wq[:, :, col : col + tw].float() * ws[:, t_idx, :].float().unsqueeze(-1)
        ).to(torch.bfloat16)
        col += tw
    return out


def rotate256_quant_int8_tiers(
    hidden_bf16: torch.Tensor,
    tier_widths: tuple[int, ...] | list[int],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Single-pass Radix-4 ConvRot-256 + per-tier per-row INT8 quantization.

    Maps ``[M, F_active] bf16 -> (xq [M, F_active] int8, xs_tiers [M, n_tiers] fp32)``.
    """
    if (
        triton is None
        or not hidden_bf16.is_cuda
        or not can_use_int8_tensor_cores(hidden_bf16.device)
        or hidden_bf16.device in _failed_sn_qtip
        or hidden_bf16.ndim != 2
        or hidden_bf16.shape[0] == 0
        or not hidden_bf16.is_contiguous()
    ):
        return None
    m, f_active = hidden_bf16.shape
    widths = [int(w) for w in tier_widths]
    if sum(widths) != f_active:
        return None
    for w in widths:
        n_blks = w // QTIP_BLOCK_SIZE
        if w % QTIP_BLOCK_SIZE != 0 or n_blks == 0 or (n_blks & (n_blks - 1)) != 0 or w > 4096:
            return None

    dev = hidden_bf16.device
    n_tiers = len(widths)
    try:
        with torch.cuda.device(dev):
            xq = torch.empty((m, f_active), dtype=torch.int8, device=dev)
            xs = torch.empty((m, n_tiers), dtype=torch.float32, device=dev)
            col = 0
            for t_idx, tw in enumerate(widths):
                _rotate256_quant_int8_tier_kernel[(m,)](
                    hidden_bf16, xq, xs,
                    F_ACTIVE=f_active, N_TIERS=n_tiers, TIER_IDX=t_idx,
                    COL_START=col, TIER_W=tw, N_BLKS=tw // QTIP_BLOCK_SIZE,
                    num_warps=2 if tw <= 2048 else 4,
                )
                col += tw
        return xq, xs
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_sn_qtip.add(dev)
        log.warning("MAGI-2 rotate256_quant_int8_tiers failed on %s: %s", dev, exc)
        return None


def swiglu7_rot256_quant_int8_tiers(
    pair_bf16: torch.Tensor,
    tier_widths: tuple[int, ...] | list[int],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Single-pass fused SwiGLU7 + Radix-4 ConvRot-256 + per-tier INT8 quant: ``[M, 2*F_active] -> (xq, xs_tiers)``."""
    if (
        triton is None
        or not pair_bf16.is_cuda
        or not can_use_int8_tensor_cores(pair_bf16.device)
        or pair_bf16.device in _failed_sn_qtip
        or pair_bf16.ndim != 2
        or pair_bf16.shape[0] == 0
        or pair_bf16.shape[1] % 2 != 0
        or not pair_bf16.is_contiguous()
    ):
        return None
    m, two_f = pair_bf16.shape
    f_active = two_f // 2
    widths = [int(w) for w in tier_widths]
    if sum(widths) != f_active:
        return None
    for w in widths:
        n_blks = w // QTIP_BLOCK_SIZE
        if w % QTIP_BLOCK_SIZE != 0 or n_blks == 0 or (n_blks & (n_blks - 1)) != 0 or w > 4096:
            return None

    dev = pair_bf16.device
    n_tiers = len(widths)
    try:
        with torch.cuda.device(dev):
            xq = torch.empty((m, f_active), dtype=torch.int8, device=dev)
            xs = torch.empty((m, n_tiers), dtype=torch.float32, device=dev)
            col = 0
            for t_idx, tw in enumerate(widths):
                _swiglu7_rot256_quant_int8_tier_kernel[(m,)](
                    pair_bf16, xq, xs,
                    F_ACTIVE=f_active, N_TIERS=n_tiers, TIER_IDX=t_idx,
                    COL_START=col, TIER_W=tw, N_BLKS=tw // QTIP_BLOCK_SIZE,
                    num_warps=2 if tw <= 2048 else 4,
                )
                col += tw
        return xq, xs
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_sn_qtip.add(dev)
        log.warning("MAGI-2 swiglu7_rot256_quant_int8_tiers failed on %s: %s", dev, exc)
        return None


def fused_sn_qtip_gate_up_swiglu_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    gs_sub: list[torch.Tensor],
    spec: dict[str, Any],
    groups,
) -> Optional[torch.Tensor]:
    """Zero-scratch fused multi-tier QTIP-L12 W_gate_up W8A8 grouped GEMM + SwiGLU7 epilogue."""
    if triton is None or len(gs_sub) != 4 or not xq.is_cuda:
        return None
    dev = xq.device
    if not can_use_int8_tensor_cores(dev) or dev in _failed_sn_qtip:
        return None
    bank, scales, lut_v1, lut_v2 = gs_sub
    if (
        xq.ndim != 2
        or xs.ndim != 1
        or xq.dtype != torch.int8
        or xs.dtype != torch.float32
        or xs.device != dev
        or xs.shape[0] != xq.shape[0]
        or bank.dtype != torch.uint8
        or scales.dtype != torch.float32
        or not (xq.is_contiguous() and xs.is_contiguous() and bank.is_contiguous() and scales.is_contiguous())
        or bank.data_ptr() % 4 != 0
    ):
        return None

    m, k_dim = xq.shape
    f_active = int(spec["f_active"])
    bank_bytes = int(spec["bytes_per_expert"])
    if m == 0:
        return torch.empty((0, f_active), dtype=torch.bfloat16, device=dev)
    if k_dim != int(spec["k_dim"]) or k_dim % QTIP_BLOCK_SIZE != 0 or bank_bytes % 4 != 0:
        return None

    tier_widths = [int(w) for w in spec["tier_widths"]]
    rates_g = spec["tier_rates_gate"]
    rates_u = spec["tier_rates_up"]
    off_g = spec["tier_offsets_gate"]
    off_u = spec["tier_offsets_up"]
    grp = prepare_tile_groups(groups)

    try:
        with torch.cuda.device(dev):
            active_e = max(1, sum(1 for c in grp.counts if c > 0))
            avg_m = m / active_e
            bm = 128 if avg_m >= 96 else (64 if avg_m >= 48 else 32)
            bn = 64
            tab = grp.device_table(dev, bm=bm)
            num_tiles = int(tab.shape[0])
            if num_tiles == 0:
                return torch.empty((0, f_active), dtype=torch.bfloat16, device=dev)

            out = torch.empty((m, f_active), dtype=torch.bfloat16, device=dev)
            l1 = lut_v1.to(dev).contiguous()
            l2 = lut_v2.to(dev).contiguous().view(-1)

            col_start = 0
            for t_idx, (tw, rg, ru) in enumerate(zip(tier_widths, rates_g, rates_u)):
                if tw % bn != 0:
                    return None
                vg, kg, nbg, nu32g = rate_params(rg)
                vu, ku, nbu, nu32u = rate_params(ru)
                grid = (num_tiles * (tw // bn),)
                _fused_sn_qtip_gate_up_tier_w8a8_kernel[grid](
                    xq, xs, bank, scales,
                    l1 if vg == 1 else l2,
                    l1 if vu == 1 else l2,
                    out, tab, num_tiles,
                    F_ACTIVE=f_active,
                    TIER_COL_START=col_start,
                    TIER_WIDTH=tw,
                    K_DIM=k_dim,
                    BANK_BYTES=bank_bytes,
                    OFF_G_BYTES=int(off_g[t_idx]),
                    OFF_U_BYTES=int(off_u[t_idx]),
                    L=QTIP_L,
                    VG=vg, KG_BITS=kg, NU32_G=nu32g, NBITS_G=nbg,
                    VU=vu, KU_BITS=ku, NU32_U=nu32u, NBITS_U=nbu,
                    BM=bm, BN=bn, GROUP_M=4,
                    num_warps=4, num_stages=2,
                )
                col_start += tw
            return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_sn_qtip.add(dev)
        log.warning("MAGI-2 fused_sn_qtip_gate_up_swiglu_prequant failed on %s: %s", dev, exc)
        return None


def fused_sn_qtip_gate_up_swiglu(
    x_bf16: torch.Tensor,
    gs_sub: list[torch.Tensor],
    spec: dict[str, Any],
    groups,
) -> torch.Tensor:
    """Fused QTIP-L12 W_gate_up grouped GEMM + clamped SwiGLU7 -> ``[M, F_active] bf16`` (with exact BF16 fallback)."""
    m, k_dim = x_bf16.shape
    f_active = int(spec["f_active"])
    if m == 0:
        return x_bf16.new_empty((0, f_active), dtype=torch.bfloat16)

    grp = prepare_tile_groups(groups)
    if (
        triton is not None
        and x_bf16.is_cuda
        and can_use_int8_tensor_cores(x_bf16.device)
        and x_bf16.device not in _failed_sn_qtip
        and x_bf16.is_contiguous()
    ):
        try:
            with torch.cuda.device(x_bf16.device):
                xq = torch.empty((m, k_dim), dtype=torch.int8, device=x_bf16.device)
                xs = torch.empty((m,), dtype=torch.float32, device=x_bf16.device)
                if k_dim <= 2048:
                    bk_q = triton.next_power_of_2(k_dim)
                    _quant_rows_int8_1pass_kernel[(m,)](
                        x_bf16, xq, xs, m, K=k_dim, BLOCK_K=bk_q, num_warps=4,
                    )
                else:
                    _quant_rows_int8_kernel[(m,)](
                        x_bf16, xq, xs, m, K=k_dim, BLOCK_K=1024, num_warps=4,
                    )
            out = fused_sn_qtip_gate_up_swiglu_prequant(xq, xs, gs_sub, spec, grp)
            if out is not None:
                return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_sn_qtip.add(x_bf16.device)
            log.warning("MAGI-2 fused_sn_qtip_gate_up_swiglu failed on %s: %s", x_bf16.device, exc)

    w_bf16 = dequant_sn_qtip_gate_up_bf16(gs_sub, spec)
    out = x_bf16.new_empty((m, f_active), dtype=torch.bfloat16)
    start = 0
    for i, count in enumerate(grp.counts):
        if count:
            end = start + count
            pair = torch.mm(x_bf16[start:end].float(), w_bf16[i].float().T)
            g = pair[:, :f_active].clamp(max=7.0)
            u = pair[:, f_active:].clamp(-7.0, 7.0)
            h = g * torch.sigmoid(1.702 * g) * (u + 1.0)
            out[start:end] = h.to(torch.bfloat16)
            start = end
    return out


def _select_multitier_down_tile(n_dim: int, grp_bm: int) -> tuple[int, int, int]:
    """Select guaranteed zero-spill ``(BM, BN, num_warps)`` for ``_grouped_w8a8_multitier_down_kernel``.

    Never uses ``(BM=128, BN=128, num_warps=4)`` which causes 642 register spills on ``sm_120``.
    Keeping ``BM * BN <= 2048 * num_warps`` guarantees ``n_spills == 0`` across all architectures.
    """
    if n_dim <= 512 or n_dim % 128 != 0:
        bm = 128 if grp_bm >= 64 else 64
        return bm, 64, 4
    bm = 64 if grp_bm >= 64 else 32
    return bm, 128, 4


def sn_qtip_down_mm(
    hidden_or_xq: torch.Tensor,
    ds_sub: list[torch.Tensor],
    spec: dict[str, Any],
    groups,
    *,
    xs: Optional[torch.Tensor] = None,
    apply_convrot: bool = True,
    wd_i8_cached: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """High-speed multi-tier ``sn_qtip_l12`` W_down grouped GEMM with exact independent per-tier scales."""
    m = hidden_or_xq.shape[0]
    n_dim = int(spec["n_dim"])
    f_active = int(spec["f_active"])
    tier_widths = [int(w) for w in spec["tier_widths"]]
    n_tiers = len(tier_widths)
    dev = hidden_or_xq.device
    if m == 0:
        return hidden_or_xq.new_empty((0, n_dim), dtype=torch.bfloat16)

    grp = prepare_tile_groups(groups)
    int8_tc_ok = hidden_or_xq.is_cuda and can_use_int8_tensor_cores(dev) and dev not in _failed_sn_qtip

    xq: Optional[torch.Tensor] = None
    xs_t: Optional[torch.Tensor] = None

    if xs is not None and hidden_or_xq.dtype == torch.int8:
        xq = hidden_or_xq.contiguous()
        xs_t = xs.float().contiguous()
    elif int8_tc_ok and triton is not None and hidden_or_xq.dtype == torch.bfloat16:
        h_contig = hidden_or_xq.contiguous()
        if apply_convrot:
            preq = rotate256_quant_int8_tiers(h_contig, tier_widths)
            if preq is not None:
                xq, xs_t = preq
        else:
            xq = torch.empty((m, f_active), dtype=torch.int8, device=dev)
            xs_t = torch.empty((m, n_tiers), dtype=torch.float32, device=dev)
            col = 0
            for t_idx, tw in enumerate(tier_widths):
                sl = h_contig[:, col : col + tw].float()
                sc = sl.abs().amax(dim=1).div_(127.0).clamp_min_(1e-8)
                xq[:, col : col + tw] = (sl / sc.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
                xs_t[:, t_idx] = sc
                col += tw

    # Path 1: GPU Triton single-launch zero-spill multi-tier INT8 Tensor Core W8A8 grouped GEMM
    if (
        int8_tc_ok
        and triton is not None
        and xq is not None
        and xs_t is not None
        and n_dim % 64 == 0
        and f_active % 64 == 0
        and n_tiers in (1, 2, 3)
        and all(tw % 64 == 0 for tw in tier_widths)
    ):
        wd_pair = wd_i8_cached if wd_i8_cached is not None else unpack_sn_qtip_down_to_int8(ds_sub, spec)
        if wd_pair is not None:
            wd_i8, ws_tiers = wd_pair
            xs_per_tier = xs_t.ndim == 2 and xs_t.shape[1] == n_tiers
            xs_flat = xs_t.reshape(-1) if xs_per_tier else xs_t.reshape(m)
            w0 = tier_widths[0]
            w1 = tier_widths[1] if n_tiers >= 2 else 0
            w2 = tier_widths[2] if n_tiers >= 3 else 0
            bm, bn, num_warps = _select_multitier_down_tile(n_dim, grp.bm)
            try:
                with torch.cuda.device(dev):
                    tab = grp.device_table(dev, bm=bm)
                    num_tiles = int(tab.shape[0])
                    if num_tiles == 0:
                        return torch.empty((0, n_dim), dtype=torch.bfloat16, device=dev)
                    out = torch.empty((m, n_dim), dtype=torch.bfloat16, device=dev)
                    _grouped_w8a8_multitier_down_kernel[(num_tiles * (n_dim // bn),)](
                        xq, xs_flat, wd_i8, ws_tiers.reshape(-1), out, tab, num_tiles,
                        N_DIM=n_dim, F_ACTIVE=f_active, N_TIERS=n_tiers,
                        XS_PER_TIER=xs_per_tier, W0=w0, W1=w1, W2=w2,
                        BM=bm, BN=bn, BK=64, GROUP_M=8,
                        num_warps=num_warps, num_stages=3,
                    )
                return out
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                _failed_sn_qtip.add(dev)
                log.warning("MAGI-2 _grouped_w8a8_multitier_down_kernel failed on %s: %s", dev, exc)

    # Path 2: Per-tier `grouped_mm_int8_w8a8_prequant` fallback on CUDA (reuses swiglu535 GEMM)
    if int8_tc_ok and xq is not None and xs_t is not None:
        wd_pair = wd_i8_cached if wd_i8_cached is not None else unpack_sn_qtip_down_to_int8(ds_sub, spec)
        if wd_pair is not None:
            wd_i8, ws_tiers = wd_pair
            xs_per_tier = xs_t.ndim == 2 and xs_t.shape[1] == n_tiers
            acc = None
            col = 0
            ok = True
            for t_idx, tw in enumerate(tier_widths):
                xq_c = xq[:, col : col + tw].contiguous()
                xs_c = xs_t[:, t_idx].contiguous() if xs_per_tier else xs_t.reshape(m).contiguous()
                wd_c = wd_i8[:, :, col : col + tw].contiguous()
                ws_c = ws_tiers[:, t_idx, :].contiguous()
                y_c = grouped_mm_int8_w8a8_prequant(xq_c, xs_c, wd_c, ws_c, grp)
                if y_c is None:
                    ok = False
                    break
                acc = y_c.float() if acc is None else (acc + y_c.float())
                col += tw
            if ok and acc is not None:
                return acc.to(torch.bfloat16)

    # Path 3: Exact BF16 CPU / sm_103 B300 / fallback path
    w_bf16 = dequant_sn_qtip_down_bf16(ds_sub, spec)
    if xs is not None and hidden_or_xq.dtype == torch.int8:
        xs_per_tier = xs.ndim == 2 and xs.shape[1] == n_tiers
        x_f = torch.empty((m, f_active), dtype=torch.float32, device=dev)
        col = 0
        for t_idx, tw in enumerate(tier_widths):
            sc = xs[:, t_idx : t_idx + 1].float() if xs_per_tier else xs.reshape(m, 1).float()
            x_f[:, col : col + tw] = hidden_or_xq[:, col : col + tw].float() * sc
            col += tw
    else:
        x_f = hidden_or_xq.float()
        if apply_convrot:
            from .weights import rotate
            x_f = rotate(x_f)

    out = hidden_or_xq.new_empty((m, n_dim), dtype=torch.bfloat16)
    start = 0
    for i, count in enumerate(grp.counts):
        if count:
            end = start + count
            out[start:end] = torch.mm(x_f[start:end], w_bf16[i].float().T).to(torch.bfloat16)
            start = end
    return out


def sn_qtip_moe_forward_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    gs_sub: list[torch.Tensor],
    gu_spec: dict[str, Any],
    ds_sub: list[torch.Tensor],
    dn_spec: dict[str, Any],
    groups,
    *,
    mode: str = "auto",
) -> torch.Tensor:
    """Adaptive full MoE MLP (``W_gate_up`` + SwiGLU7 + ConvRot-256 + ``W_down``) for pre-quantized ``(xq, xs)``."""
    grp = prepare_tile_groups(groups)
    int8_tc_ok = xq.is_cuda and can_use_int8_tensor_cores(xq.device)

    if int8_tc_ok and should_use_fused_sn_qtip_gate_up(grp, mode=mode):
        h = fused_sn_qtip_gate_up_swiglu_prequant(xq, xs, gs_sub, gu_spec, grp)
        if h is not None:
            return sn_qtip_down_mm(h, ds_sub, dn_spec, grp, apply_convrot=True)

    if int8_tc_ok:
        wg_pair = unpack_sn_qtip_gate_up_to_int8(gs_sub, gu_spec)
        if wg_pair is not None:
            pair = grouped_mm_int8_w8a8_prequant(xq, xs, wg_pair[0], wg_pair[1], grp)
            del wg_pair
            if pair is not None:
                preq = swiglu7_rot256_quant_int8_tiers(pair, dn_spec["tier_widths"])
                del pair
                if preq is not None:
                    return sn_qtip_down_mm(preq[0], ds_sub, dn_spec, grp, xs=preq[1], apply_convrot=False)

    x_bf = (xq.float() * xs.float().unsqueeze(-1)).to(torch.bfloat16)
    h = fused_sn_qtip_gate_up_swiglu(x_bf, gs_sub, gu_spec, grp)
    return sn_qtip_down_mm(h, ds_sub, dn_spec, grp, apply_convrot=True)

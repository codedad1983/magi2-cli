"""Unit tests for QTIP TCQ 1.5-bit (L=10, S=128, V=2, R=1.5) MSB-first 3-byte unpacking."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent


def _load_ops():
    root_str = str(_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from backend import w4a8_ops
    return w4a8_ops


def _reference_pack_and_decode(syms: torch.Tensor, sr: torch.Tensor, sc: torch.Tensor, lut: torch.Tensor, gs: int = 64):
    # syms: [E, N, T] values 0..7, where K = 2*T and T % 8 == 0
    e, n, t_steps = syms.shape
    k_dim = t_steps * 2
    s = syms.reshape(e, n, t_steps // 8, 8).to(torch.int32)
    u24 = (
        (s[..., 0] << 21)
        | (s[..., 1] << 18)
        | (s[..., 2] << 15)
        | (s[..., 3] << 12)
        | (s[..., 4] << 9)
        | (s[..., 5] << 6)
        | (s[..., 6] << 3)
        | s[..., 7]
    )
    packed = torch.stack([(u24 >> 16) & 0xFF, (u24 >> 8) & 0xFF, u24 & 0xFF], dim=-1).reshape(e, n, (t_steps // 8) * 3).to(torch.uint8)

    # Sequential exact state-machine reference decode
    flat_s = syms.reshape(-1, t_steps).long()
    out = torch.empty((flat_s.shape[0], k_dim), dtype=torch.float32)
    state = torch.zeros(flat_s.shape[0], dtype=torch.long)
    for step in range(t_steps):
        edge = (state << 3) | flat_s[:, step]
        out[:, 2 * step : 2 * step + 2] = lut.float()[edge]
        state = edge & 0x7F
    scale = sc.float().unsqueeze(-1) * sr.float().repeat_interleave(gs, dim=-1)
    ref = (out.reshape(e, n, k_dim) * scale).to(torch.bfloat16)
    return packed, ref


@pytest.mark.parametrize("shape", [(2, 32, 512), (2, 16, 2048)])
def test_qtip15_pytorch_matches_sequential_state_machine(shape):
    ops = _load_ops()
    e, n, k = shape
    gen = torch.Generator().manual_seed(42)
    syms = torch.randint(0, 8, (e, n, k // 2), generator=gen, dtype=torch.int32)
    lut = torch.randn((1024, 2), generator=gen, dtype=torch.float32)
    sr = torch.rand((e, n, k // 64), generator=gen).clamp(min=0.05).to(torch.float8_e4m3fn)
    sc = torch.rand((e, n), generator=gen).clamp(min=0.01).to(torch.float32)

    packed, ref = _reference_pack_and_decode(syms, sr, sc, lut, gs=64)
    got = ops._decode_qtip15_pytorch(packed, sr, sc, lut, group_size=64)
    assert got.shape == ref.shape
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, ref), f"max_diff={(got.float() - ref.float()).abs().max().item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
@pytest.mark.parametrize("shape", [(2, 64, 512), (2, 32, 2048)])
def test_qtip15_triton_matches_pytorch_exact(shape):
    ops = _load_ops()
    if ops.triton is None:
        pytest.skip("Triton not installed")
    e, n, k = shape
    gen = torch.Generator().manual_seed(123)
    syms = torch.randint(0, 8, (e, n, k // 2), generator=gen, dtype=torch.int32)
    lut = torch.randn((1024, 2), generator=gen, dtype=torch.float32)
    sr = torch.rand((e, n, k // 64), generator=gen).clamp(min=0.05).to(torch.float8_e4m3fn)
    sc = torch.rand((e, n), generator=gen).clamp(min=0.01).to(torch.float32)

    packed, ref = _reference_pack_and_decode(syms, sr, sc, lut, gs=64)
    got_pt = ops._decode_qtip15_pytorch(packed.cuda(), sr.cuda(), sc.cuda(), lut.cuda(), group_size=64)
    got_tr = ops._unpack_qtip15_rotated_triton(packed.cuda(), sr.cuda(), sc.cuda(), lut.cuda(), group_size=64)
    assert torch.equal(got_tr.cpu(), ref), f"triton vs ref max_diff={(got_tr.cpu().float() - ref.float()).abs().max().item()}"
    assert torch.equal(got_tr, got_pt), f"triton vs pt max_diff={(got_tr.float() - got_pt.float()).abs().max().item()}"

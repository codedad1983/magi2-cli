"""The AMD paths: chosen only on a ROCm build, and with the same result as the plain formula. Runs on the CPU."""
import types

import pytest
import torch

from backend import expert_kernels, int8_experts, rocm_guard
from backend import w4a8_ops

CARD = torch.device("cuda", 0)


def _amd(monkeypatch, arch: str) -> None:
    monkeypatch.setattr(torch.version, "hip", "6.4", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(gcnArchName=arch))
    monkeypatch.setattr(rocm_guard, "_skip_cache", {})
    monkeypatch.delenv("MAGI2_ROCM_GEMM", raising=False)


def test_an_nvidia_build_never_takes_the_amd_paths(monkeypatch) -> None:
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setenv("MAGI2_ROCM_GEMM", "rocblas")
    assert not rocm_guard.on_rocm()
    assert not rocm_guard.skip_triton_bf16_gemm(CARD)


@pytest.mark.parametrize("arch, skip", [("gfx1030", True), ("gfx1010:xnack-", True), ("", True), ("gfx1100", False), ("gfx1201", False)])
def test_the_card_decides(monkeypatch, arch, skip) -> None:
    _amd(monkeypatch, arch)
    assert rocm_guard.skip_triton_bf16_gemm(CARD) is skip
    assert not int8_experts.usable(CARD)


def test_the_fallback_gives_the_same_result(monkeypatch) -> None:
    _amd(monkeypatch, "gfx1030")
    torch.manual_seed(0)
    counts = [70, 0, 3, 129, 1]
    x, w = torch.randn(sum(counts), 256).bfloat16(), (torch.randn(5, 128, 256) * 0.1).bfloat16()
    owner = torch.repeat_interleave(torch.arange(5), torch.tensor(counts))
    full = torch.einsum("rk,rnk->rn", x.double(), w.double()[owner])
    gate, up = full.split(64, dim=1)
    gate = gate.clamp(max=7.0)
    wanted = gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7.0, 7.0) + 1.0)
    assert torch.allclose(expert_kernels.gate_up(x, w, counts).double(), wanted, atol=0.02, rtol=0.01)
    spans = expert_kernels.tiles(counts, 32, x.device)
    assert spans == [(0, 70, 0), (70, 73, 2), (73, 202, 3), (202, 203, 4)]
    assert torch.allclose(w4a8_ops._grouped_mm_triton(x, w, spans, 32).double(), full, atol=0.02, rtol=0.01)


def test_both_tile_tables_give_one_span_per_expert() -> None:
    own_end = torch.tensor([[0, 64, 0], [64, 70, 0], [70, 73, 2]])
    expert_end = torch.tensor([[0, 70, 0], [64, 70, 0], [70, 73, 2]])
    assert rocm_guard.expert_spans(own_end) == rocm_guard.expert_spans(expert_end) == [(0, 70, 0), (70, 73, 2)]

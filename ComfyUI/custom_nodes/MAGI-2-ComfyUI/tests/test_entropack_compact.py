"""Bounds and numerical parity of the optional E8 path."""

import pytest
import torch

from backend import int8_experts


def compact_module():
    pytest.importorskip("triton")
    from backend import entropack_compact

    return entropack_compact


def test_half_unit_bounds():
    compact = compact_module()
    # Alphabet edges for each coset, including the final parity coordinate.
    meta = (
        [[1, 0, 0, 2]] + [[1, -64, 0, 128] for _ in range(14)] + [[1, -32, 0, 64]] * 2
    )
    assert compact.fits(meta)
    assert not compact.fits(meta[:-1])
    for pos in range(1, 17):
        _, lo, _, count = meta[pos]
        for out_of_range in ([1, lo - 1, 0, count], [1, lo, 0, count + 1]):
            changed = meta.copy()
            changed[pos] = out_of_range
            assert not compact.fits(changed)


@pytest.mark.parametrize("cols", [512, 2048])
def test_half_units_preserve_int8_and_scales(cols):
    if not torch.cuda.is_available() or not int8_experts.usable(torch.device("cuda")):
        pytest.skip("Needs an INT8-capable NVIDIA GPU and Triton")
    compact = compact_module()
    from backend.w4a8_ops import hadamard

    device = torch.device("cuda")
    h = hadamard(16, device).half().contiguous()
    gen = torch.Generator(device=device).manual_seed(7)
    values = torch.randint(
        -128, 128, (32, cols), generator=gen, dtype=torch.int8, device=device
    )
    values[0].zero_()
    scales = torch.rand(32, generator=gen, device=device) * 0.02 + 1e-6
    weights = (values.float() * 0.5 * scales[:, None]).bfloat16()
    codes, steps = int8_experts.rotate_quant_weights(weights.view(2, 16, cols), h)
    out_scale = torch.empty_like(steps)
    rows = 2 if cols == 512 else 1
    compact._convert[(32 // rows,)](
        values, scales, h, values, out_scale, cols, rows, num_warps=1
    )
    assert torch.equal(out_scale, steps)
    assert torch.equal(values.view_as(codes), codes)


def test_mismatched_scale_returns_reference_and_disables_compact(monkeypatch):
    from backend.entropack_ops import EntroPackSlabReader

    reader = object.__new__(EntroPackSlabReader)
    reader._compact_ok = {"down": True}
    reader._compact_verified = set()
    reader._compact_kernel = object()
    reader._h16 = None
    reader.compact_fallbacks = 0
    reference = (torch.ones(1, dtype=torch.int8), torch.ones(1))
    candidate = (reference[0], torch.zeros(1))
    reader._decompress_gpu_blob = lambda key, blob, compact_shape=None: (
        candidate if compact_shape else torch.zeros(1)
    )
    monkeypatch.setattr(int8_experts, "rotate_quant_weights", lambda *args: reference)
    assert reader.compact_weights("down", "dn", (1, 1, 1), object()) is reference
    assert reader._compact_kernel is None
    assert reader.compact_fallbacks == 1

"""The tools that make and measure EntroPack versions, without a card."""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "entropack"))
import common  # noqa: E402
import importance as imp  # noqa: E402


def table(seed=0):
    rng = np.random.default_rng(seed)
    return {layer: tuple(rng.lognormal(0, 2, (16, 256, 3)) for _ in range(2)) for layer in common.LAYERS}


@pytest.mark.parametrize("bits", [1.8, 2.5, 3.4])
def test_plan_keeps_the_average_and_gives_more_to_what_matters(bits):
    weights, low = table(), common.lowest_bits(bits)
    plan = common.plan_bits(weights, bits, low, 5.0)
    assert plan["average"] <= bits and plan["average"] == pytest.approx(bits, abs=0.01)
    assert all(ratio < 1 for ratio in plan["error_against_same_bits"])
    for layer in common.LAYERS:
        assert np.array_equal(np.sort(plan["order"][layer]), np.tile(np.arange(256), (16, 1)))
        gate_up, _ = plan["bits"][layer]
        assert len(gate_up) == 128 and low <= min(gate_up) and max(gate_up) <= 5.0
        assert np.mean(gate_up[::8]) >= np.mean(gate_up[7::8])  # the first slab of a head against the last


def test_plan_refuses_an_average_outside_the_limits():
    with pytest.raises(ValueError, match="not possible"):
        common.plan_bits(table(), 6.0, 1.2, 5.0)


def test_a_half_written_file_is_not_finished(tmp_path):
    head = json.dumps({"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
    whole = struct.pack("<Q", len(head)) + head + b"1234"
    (tmp_path / "x").write_bytes(whole)
    assert "a" in common.header(tmp_path / "x")
    for broken in (whole[:-1], b"", b"12345678901234567890"):
        (tmp_path / "x").write_bytes(broken)
        with pytest.raises(ValueError):
            common.header(tmp_path / "x")


def swiglu(pair):
    gate, line = pair.chunk(2, -1)
    gate = gate.clamp(max=7)
    return gate * torch.sigmoid(1.702 * gate) * (line.clamp(-7, 7) + 1)


def test_importance_predicts_the_change_of_a_real_error():
    """The numbers say how much the result changes when noise is added to the weights. Here the noise is really added."""
    torch.manual_seed(0)
    dim, neurons, counts, sizes = 32, 48, [40, 0, 60], [50, 30, 20]
    x = torch.randn(100, dim) * 2
    w_up, w_down = torch.randn(3, 2 * neurons, dim) * 0.4, torch.randn(3, dim, neurons) * 0.2
    who = torch.repeat_interleave(torch.arange(3), torch.tensor(counts))
    tokens, weights = torch.randperm(100), torch.rand(100)

    class Reader:
        device = "cpu"

        @staticmethod
        def _grouped_mm(rows, w, *_):
            return torch.einsum("nd,nmd->nm", rows, w[who])

    reader, recorder = Reader(), imp.ImportanceRecorder(picture_share=1.0)

    def run(up, down, watched=False):
        pair = reader._grouped_mm(x[tokens], up, None, 0)
        hid = swiglu(pair)
        if watched:
            recorder.hidden(hid, 2, 64, counts, tokens, weights, down, pictures=50)
        return reader._grouped_mm(hid, down, None, 0) * weights[:, None]

    recorder.begin_layer(5, "cpu", 256, neurons)
    recorder.watch(reader, sizes)
    recorder.watch(reader, sizes)  # every layer calls it again
    right = run(w_up, w_down, watched=True)
    recorder.end_layer()
    Reader._grouped_mm, reader = Reader.__dict__["_grouped_mm"], Reader()
    found = recorder.sums[5][:, 2, 64:67]
    kind = torch.bucketize(tokens, torch.tensor([50, 80]), right=True)
    size, share = [w.square().mean((1, 2), keepdim=True).sqrt() for w in (w_up, w_down)], 1e-3
    for which in (0, 1):
        real = torch.zeros(3, 3)
        for _ in range(300):
            noise = [torch.randn_like(w) * s * share**0.5 * (which == i) for i, (w, s) in enumerate(zip((w_up, w_down), size))]
            wrong = (run(w_up + noise[0], w_down + noise[1]) - right).square().sum(1) / share / 300
            real.view(-1).index_add_(0, who * 3 + kind, wrong)
        assert torch.allclose(real.double(), found[which], rtol=0.12)
    assert recorder.sums[5][:, 2, 65].sum() == 0  # no token went there


def test_importance_is_saved_in_the_order_of_the_original(tmp_path):
    recorder = imp.ImportanceRecorder()
    recorder.sums = {li: torch.rand(3, 16, 256, 3, dtype=torch.float64) for li in common.LAYERS}
    places = torch.stack([torch.randperm(256) for _ in range(16)])
    recorder.save(tmp_path / "a.safetensors", {})
    recorder.order = dict.fromkeys(common.LAYERS, places)
    recorder.save(tmp_path / "b.safetensors", {})
    plain, moved = (common.importance(tmp_path / f"{name}.safetensors") for name in "ab")
    for role in (0, 1):
        assert np.allclose(np.take_along_axis(moved[9][role], places.numpy()[:, :, None], 1), plain[9][role])

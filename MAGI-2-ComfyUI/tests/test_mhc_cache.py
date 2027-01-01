from types import SimpleNamespace as NS

import pytest
import torch

from backend.entropack_ops import EntroPackMagi2Wrapper
from backend.mhc_cache import StreamCache


class Branch:
    def __init__(self, matrix):
        self.matrix = matrix

    def pre(self):
        return None, self.matrix, None


class Layer:
    def __init__(self, matrix):
        self.mhc_attn = Branch(matrix)
        self.mhc_mlp = Branch(matrix.transpose(1, 2))
        self.mlp = NS()

    def forward(self, x):
        for branch in (self.mhc_attn, self.mhc_mlp):
            x.copy_(torch.bmm(branch.pre()[1], x.view(-1, 4, 2)).flatten(1) + 0.01)
        return x


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_middle_layers(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    matrices = torch.eye(4, device=device).expand(257, 4, 4)
    layers = [Layer(matrices.roll(i % 4, 1)) for i in range(40)]
    loads, progress = [], []
    wrapper = EntroPackMagi2Wrapper.__new__(EntroPackMagi2Wrapper)
    wrapper.model = NS(block=NS(layers=layers))
    wrapper.stream_cache = StreamCache(16)
    wrapper._step_idx, wrapper.total_steps = 0, 16
    wrapper.telemetry, wrapper.reader = NS(enabled=False), NS()
    wrapper.interrupt_cb = None
    wrapper.layer_progress_cb = lambda i, n: progress.append(i)
    wrapper._load_layer = loads.append
    wrapper._unload_layer = lambda i: None
    wrapper._install_wrappers()
    for step in range(16):
        loads.clear()
        x = torch.full((257, 8), step / 16, device=device)
        x[:, 0] += 1
        expected = x + 0.8
        for layer in layers:
            x = layer.forward(x)
        torch.testing.assert_close(x, expected, atol=1e-5, rtol=1e-5)
        assert loads == ([0, 39] if step in (4, 6, 8, 10, 12) else list(range(40)))
        assert "pre" not in vars(layers[1].mhc_attn)
    assert progress == list(range(1, 41)) * 16
    assert wrapper._step_idx == 16


def test_the_copy_has_to_fit_on_the_card():
    from backend.mhc_cache import copy_gb, fits
    from backend.pipeline import memory_needed

    long, short = 115_723, 57_000  # 1280x720, 5 s at 25 and at 12.5 fps
    assert 5.0 < copy_gb(long) < 5.6
    assert not fits(long, memory_needed(long), 30.5) and fits(short, memory_needed(short), 30.5)  # 32 GB card
    assert fits(short, memory_needed(short), 22.5) and not fits(long, memory_needed(long), 22.5)  # 24 GB card


def test_resume_without_anchor():
    cache = StreamCache(16)
    cache.begin(4)
    assert not cache.replay


@torch.no_grad()
def test_native_mhc_composition():
    from backend.native.transformer import HyperConnection

    cache = StreamCache(16)
    cache.begin(3)
    layer = NS(mhc_attn=HyperConnection(4, 8, 1), mhc_mlp=HyperConnection(4, 8, 1))
    x = torch.linspace(-1, 1, 96).view(3, 4, 8)
    cache.start(x.flatten(1))
    expected = x.flip(1)
    probe = expected.flatten(1).clone()
    with cache.track(layer):
        for i, branch in enumerate((layer.mhc_attn, layer.mhc_mlp)):
            branch.proj.weight.zero_()
            branch.bias.copy_(torch.arange(24).roll(i * 5).float() / 4)
            post, mix, _ = branch.pre(x, NS(sizes=[3]))
            out = torch.full((3, 8), 0.25 + i)
            x = branch.post(x, out, post, mix)
            expected = branch.post(expected, out, post, mix)
    cache.finish(3, x.flatten(1))
    cache.begin(4)
    cache.transform(probe)
    torch.testing.assert_close(probe, expected.flatten(1))


def test_eight_steps_reuse_only_the_fifth():
    cache = StreamCache(8)
    assert [s + 1 for s in range(8) if cache.scheduled(s)] == [5]


def test_the_error_names_only_what_has_to_change():
    from backend.mhc_cache import check_settings

    check_settings(True, True, 8, 1, False, False, "euler, magi2_shifted")
    with pytest.raises(ValueError) as error:
        check_settings(True, False, 8, 1, False, True, "uni_pc_bh2, magi2_shifted")
    text = str(error.value)
    assert "unipc2_bh2_logsnr" in text and "now: uni_pc_bh2" in text and "LoRA" in text
    assert "steps to 8" not in text and "EntroPack" not in text and "grow" not in text

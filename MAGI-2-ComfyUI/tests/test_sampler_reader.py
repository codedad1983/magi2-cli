"""Stop at the first real streaming reader, before running the transformer."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from backend import pipeline
from backend.native import transformer


@pytest.mark.parametrize("routed", [False, True])
def test_streaming_reader_per_call(tmp_path, monkeypatch, routed):
    from backend import pread_safetensors as reader

    class SeenReader(Exception):
        pass

    path = tmp_path / "unet.safetensors"
    path.touch()
    callback = Mock() if routed else None

    def inspect_shard(self, filename, direct_io=True, *, direct_read=None):
        assert filename == path
        assert direct_io
        assert direct_read is callback
        raise SeenReader

    monkeypatch.setattr(reader._SingleSafetensors, "__init__", inspect_shard)
    monkeypatch.setattr(pipeline, "ensure_magi2_imports", lambda _: None)
    monkeypatch.setattr(pipeline, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline, "free_memory", lambda *args, **kwargs: None)
    model = Mock(block=SimpleNamespace(layers=[]))
    monkeypatch.setattr(transformer, "Magi2Transformer", lambda cfg: model)
    bundle = {"model_path": path, "code_dir": tmp_path, "swap": pipeline.SwapConfig(vram_preset="Manual")}
    opts = {"direct_read": callback} if routed else {}
    with pytest.raises(SeenReader):
        pipeline.sample_latents(bundle, {"text": torch.zeros(1)}, 896, 512, 5.0, 12.5, 16, 8, 42, **opts)

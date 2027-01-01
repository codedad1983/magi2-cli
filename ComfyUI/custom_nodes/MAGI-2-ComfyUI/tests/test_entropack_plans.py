"""Plan lifetime tests without requiring CUDA or the optional EntroPack package."""

from types import SimpleNamespace

import pytest
import torch

from backend.entropack_ops import EntroPackSlabReader


class Blob:
    is_cuda = True
    device = torch.device("cuda:0")

    def __init__(self, address, size=32):
        self.address = address
        self.size = size

    def data_ptr(self):
        return self.address

    def numel(self):
        return self.size


@pytest.fixture
def reader(monkeypatch):
    r = object.__new__(EntroPackSlabReader)
    r._ep_meta_cache = {}
    r._decode_cache = {}
    r._decode_limit = 2
    r._decode_bytes = 0
    r._decode_budget = 2 << 20
    r._vram_cache = {}
    r.decode_hits = r.decode_misses = 0
    r.stream = SimpleNamespace(cuda_stream=7)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: r.stream)
    r.cfg = object()
    r._cfg_for_key = lambda *a, **kw: r.cfg
    r._ep = SimpleNamespace(
        CompressedTensor=SimpleNamespace(
            from_state_dict=lambda state: SimpleNamespace(
                **state, device=state["entropack_quant_state"].device
            )
        ),
        decompress=lambda compressed, cfg: compressed,
    )
    return r


def test_reused_slot_separates_keys_and_bounds_growth(reader):
    decode = reader._decompress_gpu_blob
    a = decode("a", Blob(10))
    b = decode("b", Blob(10))
    assert a is not b
    assert decode("a", Blob(10)) is a
    assert decode("b", Blob(10)) is b
    assert decode("c", Blob(10)) is not decode("c", Blob(10))
    assert len(reader._decode_cache) == 2
    assert reader.decode_hits == 2
    reader.clear_vram_cache()
    assert not reader._decode_cache
    reader._decode_limit = 0
    assert decode("a", Blob(10)) is not decode("a", Blob(10))


def test_rebind_after_move_resize_config_or_stream_change(reader):
    decode = reader._decompress_gpu_blob
    a = decode("a", Blob(10))
    b = decode("a", Blob(11))
    c = decode("a", Blob(11, 64))
    reader.cfg = object()
    d = decode("a", Blob(11, 64))
    reader.stream.cuda_stream += 1
    e = decode("a", Blob(11, 64))
    assert len({id(x) for x in (a, b, c, d, e)}) == 5
    assert len(reader._decode_cache) == 1


def test_slot_growth_releases_retired_storage(reader):
    reader.device = torch.device("cpu")
    reader._gpu_slab = {"gu": Blob(10)}
    reader._decompress_gpu_blob("a", Blob(10))
    reader._decompress_gpu_blob("b", Blob(20))
    reader._get_gpu_slot("gu", 80)
    assert set(reader._decode_cache) == {"b"}


def test_failed_decode_never_publishes_entry(reader):
    def fail(*args):
        raise ValueError("invalid slab")

    reader._ep.decompress = fail
    with pytest.raises(ValueError, match="invalid slab"):
        reader._decompress_gpu_blob("a", Blob(10))
    assert not reader._decode_cache


def test_budget_does_not_evict_other_keys(reader):
    reader._decode_budget = 64 << 10
    a = reader._decompress_gpu_blob("a", Blob(10))
    reader._decompress_gpu_blob("b", Blob(20))
    assert reader._decompress_gpu_blob("a", Blob(10)) is a
    assert set(reader._decode_cache) == {"a"}
    assert reader._decode_bytes == 64 << 10
    reader.clear_vram_cache()
    assert reader._decode_bytes == 0


@pytest.mark.parametrize(
    "populate,legacy", [(False, False), (False, True), (True, False), (True, True)]
)
def test_linux_preparation_before_registration(monkeypatch, populate, legacy):
    """Test page ordering without touching CUDA or mapping host memory."""
    from backend import pread_safetensors as io

    events = []
    libc = SimpleNamespace(
        mmap=lambda *args: 4096,
        munmap=lambda *args: events.append("release"),
    )

    def register(*args):
        events.append("register")
        return 1  # exercise normal allocation fallback without dereferencing the fake address

    monkeypatch.setattr(io.sys, "platform", "linux")
    monkeypatch.setattr(
        io,
        "_load_linux_pin_libs",
        lambda: (libc, SimpleNamespace(cudaHostRegister=register)),
    )
    monkeypatch.setattr(io, "_touch_pages", lambda *args: events.append("populate"))
    monkeypatch.setattr(io, "_EXACT_PIN_WARNED", True)
    monkeypatch.setattr(io, "_EXACT_PIN_MIN_BYTES", 1)
    monkeypatch.setattr(io, "FILL_FIRST", legacy)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        io, "_empty_pinned", lambda size, dtype, pin: torch.empty(size, dtype=dtype)
    )
    out = io.alloc_exact_pinned((512,), torch.uint8, populate=populate)
    assert out.numel() == 512
    assert events == (["populate"] if legacy or populate else []) + [
        "register",
        "release",
    ]
    assert io.FILL_FIRST is legacy

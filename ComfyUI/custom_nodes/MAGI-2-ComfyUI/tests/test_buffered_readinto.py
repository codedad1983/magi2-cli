"""Exercise the Windows buffered path even on hosts with preadv."""
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from backend import pread_safetensors as reader


def test_buffered_readinto(tmp_path, monkeypatch):
    contents = bytes(range(256)) * 160
    path = tmp_path / "test.bin"
    path.write_bytes(contents)
    with path.open("rb", buffering=0) as source:
        shard = SimpleNamespace(_fd=source.fileno(), path=path, _io_lock=threading.Lock())
        monkeypatch.setattr(reader, "os", SimpleNamespace())
        calls = []

        class ShortRead(io.FileIO):
            def readinto(self, dst):
                calls.append(len(dst))
                return super().readinto(dst[:1021])

        monkeypatch.setattr(reader, "io", SimpleNamespace(FileIO=ShortRead))

        def check(offset):
            data = torch.full((4099,), 19, dtype=torch.uint8)
            reader._SingleSafetensors._read_into_cpu(shard, offset, 4097, data[1:-1])
            assert data.numpy().tobytes() == b"\x13" + contents[offset:offset + 4097] + b"\x13"

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(check, (0, 3409, 6200, 23456, len(contents) - 4097)))
        assert len(calls) >= 25
        with pytest.raises(RuntimeError, match="Unexpected EOF"):
            check(len(contents) - 4096)
        source.seek(0)
        assert source.read(8) == contents[:8]

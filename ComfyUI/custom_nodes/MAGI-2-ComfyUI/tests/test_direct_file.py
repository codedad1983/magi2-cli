"""The reader without the page cache gives the bytes of the file, also with several threads."""

import mmap
import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from backend.pread_safetensors import DirectFile

PAGE = 4096


def test_same_bytes_from_several_threads(tmp_path):
    data = random.Random(1).randbytes((5 << 20) + 123)
    path = tmp_path / "part ä.bin"
    path.write_bytes(data)
    try:
        file = DirectFile(path)
    except OSError as exc:
        pytest.skip(str(exc))

    def read(i):
        at = (i * 37 % 1200) * PAGE
        buf = mmap.mmap(-1, 1 << 20)  # aligned to a page
        got = file.read_into(memoryview(buf), at)
        want = data[at:at + (1 << 20)]
        return got == len(want) and buf[:got] == want

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(read, range(200)))
    file.close()

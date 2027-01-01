"""safetensors 索引和直读：绕开系统文件缓存，多线程把一整层读进对齐好的内存。"""

from __future__ import annotations

import ctypes
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

PAGE = 4096
CHUNK = 16 * 1024 * 1024
JOIN_GAP = 1024 * 1024  # 相隔很近的两段合成一次读取


@dataclass(frozen=True)
class Entry:
    file: Path
    offset: int  # 文件内绝对位置
    size: int
    dtype: str
    shape: tuple


def read_header(path: Path) -> tuple[dict, int]:
    """(张量表, 数据区起点)。"""
    with open(path, "rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        if not 0 < size <= 512 * 1024 * 1024:
            raise ValueError(f"不是有效的 safetensors 文件：{path}")
        header = json.loads(handle.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


INDEX, INDEX_END, MANIFEST = "model.safetensors.index.json", ".safetensors.index.json", "magi2_int4.json"


def index_file(path: Path) -> Path:
    """分片文件夹的索引；不叫标准名字时，文件夹里只有一个索引也认。"""
    if path.name.endswith(".index.json") or (path / INDEX).is_file():
        return path if path.name.endswith(".index.json") else path / INDEX
    others = list(path.glob("*" + INDEX_END))
    return others[0] if len(others) == 1 else path / INDEX


def index_names(path: Path) -> dict[str, str]:
    """分片模型的索引：张量名 -> 文件名。"""
    index = index_file(path)
    if not index.is_file():
        raise FileNotFoundError(f"文件夹里没有索引文件 {INDEX}，模型可能没下载完整：{index.parent}")
    return json.loads(index.read_text(encoding="utf-8"))["weight_map"]


def _split_experts(path: Path) -> dict[str, list]:
    """RedRoman INT4：专家切成几千个小文件，清单另存一份。返回 专家名 -> 按顺序排好的文件。"""
    folder = index_file(path).parent
    manifest = folder / MANIFEST
    if not manifest.is_file():
        if any(folder.glob("experts-*.safetensors")):
            raise FileNotFoundError(f"缺少清单 {MANIFEST}，这个模型还没下载（或作者还没上传）完整：{folder}")
        return {}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("format") != "magi2-int4.s4-g64-v1":
        raise ValueError(f"暂不支持这种专家清单：{data.get('format')}")
    banks = {}
    for name, bank in data["banks"].items():
        parts, at = sorted(bank["parts"]), 0
        for start, stop, file in parts:
            if start != at or Path(file).name != file:
                raise ValueError(f"专家清单有问题：{name} 从 {start} 开始的一段")
            at = stop
        if at != bank["shape"][0]:
            raise ValueError(f"专家清单不完整：{name}")
        banks[name] = [file for _, _, file in parts]
    return banks


def _is_single(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() == ".safetensors"


def tensor_names(path: Path) -> list[str]:
    """只为判断内容用的名字列表；有索引就不必逐个打开分片。"""
    path = Path(path)
    if _is_single(path):
        return list(read_header(path)[0])
    return [*index_names(path), *_split_experts(path)]


def model_files(path: Path) -> list[Path]:
    path = Path(path)
    if _is_single(path):
        return [path]
    index = index_file(path)
    names = set(index_names(path).values())
    names.update(file for files in _split_experts(path).values() for file in files)
    files = [index.parent / name for name in sorted(names)]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"模型没下载完整，缺少 {len(missing)} 个分片，例如 {missing[0]}（{index.parent}）")
    return files


def read_index(path: Path) -> dict[str, Entry]:
    entries, path = {}, Path(path)
    banks = {} if _is_single(path) else _split_experts(path)
    pieces = {file: f"{name}.int4_{i:04d}." for name, files in banks.items() for i, file in enumerate(files)}
    for file in model_files(path):
        header, base = read_header(file)
        length = file.stat().st_size
        for name, info in header.items():
            start, stop = info["data_offsets"]
            if base + stop > length:
                raise ValueError(f"文件不完整，请重新下载：{file}")
            entries[pieces.get(file.name, "") + name] = Entry(file, base + start, stop - start, info["dtype"], tuple(info["shape"]))
    return entries


def read_small(entry: Entry) -> bytes:
    with open(entry.file, "rb") as handle:
        handle.seek(entry.offset)
        return handle.read(entry.size)


class Span:
    """文件里的一段连续区域，以及它在这一层缓冲区里的位置（两边都按 4096 对齐）。"""

    __slots__ = ("file", "start", "size", "at")

    def __init__(self, file, start, size, at):
        self.file, self.start, self.size, self.at = file, start, size, at


def layout(entries: dict[str, Entry]) -> tuple[list[Span], dict[str, int], int]:
    """一组张量在缓冲区里的排布：(读取段, 张量名 -> 缓冲区偏移, 总字节数)。"""
    spans, places, cursor = [], {}, 0
    for name, e in sorted(entries.items(), key=lambda kv: (str(kv[1].file), kv[1].offset)):
        last = spans[-1] if spans else None
        if last is None or last.file != e.file or e.offset > last.start + last.size + JOIN_GAP:
            if last is not None:
                last.size = -(-last.size // PAGE) * PAGE
                cursor = last.at + last.size
            start = e.offset // PAGE * PAGE
            last = Span(e.file, start, 0, cursor)
            spans.append(last)
        last.size = max(last.size, e.offset + e.size - last.start)
        places[name] = last.at + e.offset - last.start
    if spans:
        spans[-1].size = -(-spans[-1].size // PAGE) * PAGE
        cursor = spans[-1].at + spans[-1].size
    return spans, places, cursor


# --------------------------------------------------------------------------- 直读


class _Overlapped(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_void_p), ("internal_high", ctypes.c_void_p),
                ("offset", ctypes.c_ulong), ("offset_high", ctypes.c_ulong), ("event", ctypes.c_void_p)]


class Reader:
    """多线程直读。每个线程各开各的句柄，Windows 上同一个句柄的读取会排队。"""

    def __init__(self, threads: int = 6):
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="magi2-read")
        self._local, self._handles, self._lock = threading.local(), [], threading.Lock()
        self._kernel = None
        if os.name == "nt":
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateFileW.restype = ctypes.c_void_p
            k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p,
                                      ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
            k.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p]
            k.CloseHandle.argtypes = [ctypes.c_void_p]
            self._kernel = k

    def _handle(self, file: Path):
        table = self._local.__dict__.setdefault("table", {})
        if file not in table:
            if self._kernel:
                # 只读、允许别人同时读写、FILE_FLAG_NO_BUFFERING
                handle = self._kernel.CreateFileW(str(file), 0x80000000, 7, None, 3, 0x20000000, None)
                if handle in (None, ctypes.c_void_p(-1).value):
                    raise ctypes.WinError(ctypes.get_last_error())
            else:
                handle = os.open(file, os.O_RDONLY)
            table[file] = handle
            with self._lock:
                self._handles.append(handle)
        return table[file]

    def _read(self, file: Path, offset: int, address: int, size: int) -> int:
        handle = self._handle(file)
        if self._kernel:
            where = _Overlapped(offset=offset & 0xFFFFFFFF, offset_high=offset >> 32)
            count = ctypes.c_ulong()
            if not self._kernel.ReadFile(handle, address, size, ctypes.byref(count), ctypes.byref(where)):
                raise ctypes.WinError(ctypes.get_last_error())
            return count.value
        view = memoryview((ctypes.c_ubyte * size).from_address(address)).cast("B")
        count = os.preadv(handle, [view], offset)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(handle, offset, size, os.POSIX_FADV_DONTNEED)
        return count

    def _piece(self, span: Span, address: int, begin: int) -> None:
        size, done = min(CHUNK, span.size - begin), 0
        length = os.path.getsize(span.file)
        need = min(size, length - span.start - begin)  # 最后一页可能超出文件末尾
        while done < need:
            got = self._read(span.file, span.start + begin + done, address + span.at + begin + done, size - done)
            if got <= 0:
                raise OSError(f"读取模型失败：{span.file}")
            done += got

    def load(self, spans: list[Span], address: int) -> None:
        """把各段读到 ``address`` 开始的缓冲区（必须按 4096 对齐）。"""
        jobs = [self._pool.submit(self._piece, s, address, b) for s in spans for b in range(0, s.size, CHUNK)]
        errors = [j.exception() for j in jobs]
        for error in errors:
            if error:
                raise error

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for handle in self._handles:
            self._kernel.CloseHandle(handle) if self._kernel else os.close(handle)
        self._handles.clear()

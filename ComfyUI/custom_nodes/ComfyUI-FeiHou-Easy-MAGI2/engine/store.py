"""权重分层存放：每层整体放在显存、内存或硬盘，每步按 0→39 顺序取用。

放在哪里由 tiering 的计划决定，运行中不会偷偷改；提前读取只改变搬运的先后，不改变计算结果。
不在显存、也不在锁页内存里的层，由后台线程提前搬到两块轮换的缓冲区。
缓冲区也算在锁页上限里：Windows 上锁页内存占的是显卡的“共享显存”，锁多了连正常申请显存都会报 CUDA OOM。
"""

from __future__ import annotations

import contextlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import checkpoint, codec, disk, lora

_DTYPES = {
    "F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "F8_E4M3": torch.float8_e4m3fn,
    "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16,
}
SLOTS = 2


def _aligned(size: int, pinned: bool) -> torch.Tensor:
    """按 4096 对齐的内存（硬盘直读的要求）。"""
    raw = torch.empty(size + disk.PAGE, dtype=torch.uint8, pin_memory=pinned)
    start = -raw.data_ptr() % disk.PAGE
    return raw[start : start + size]


class _Group:
    """一层（或首尾适配器）的全部张量：在文件里的位置、在缓冲区里的位置、压缩方式。"""

    def __init__(self, described: checkpoint.Group):
        self.entries, self.tensors, self.packed = described.entries, described.tensors, described.packed
        self.spans, self.places, self.size = disk.layout(self.entries)
        for name, e in self.entries.items():
            if e.dtype not in _DTYPES:
                raise ValueError(f"不支持的数据类型 {e.dtype}：{name}")

    def locate(self, host: torch.Tensor, name: str, rows: tuple[int, int] | None = None):
        """(依次拼接的各段内存, 数据类型, 形状)。分段存放的张量在这里接成一个。"""
        entries = [(self.entries[n], self.places[n]) for n in self.tensors[name]]
        first = entries[0][0]
        if len(entries) == 1 and rows is None:
            return [host[entries[0][1] : entries[0][1] + first.size]], _DTYPES[first.dtype], first.shape
        length = sum(e.shape[0] for e, _ in entries)
        begin, end = rows or (0, length)
        pieces, at = [], 0
        for e, start in entries:
            low, high = max(begin - at, 0), min(end - at, e.shape[0])
            if low < high:
                stride = e.size // e.shape[0]
                pieces.append(host[start + low * stride : start + high * stride])
            at += e.shape[0]
        return pieces, _DTYPES[first.dtype], (end - begin, *first.shape[1:])


class Layer:
    """正在计算的一层。``get`` 取小权重；``experts`` 按头取专家（可提前发起传输）。"""

    def __init__(self, store: "Store", index: int, host: torch.Tensor | None, resident: dict | None):
        self._store, self._group, self._index = store, store.groups[index], index
        self._host, self._resident, self._books, self._held = host, resident, {}, []

    def _tensor(self, name: str, rows=None) -> torch.Tensor:
        if self._resident is not None:
            value = self._resident[name]
            return value if rows is None else value[rows[0] : rows[1]]
        return self._store.upload(*self._group.locate(self._host, name, rows))

    def has(self, name: str) -> bool:
        return name in self._group.tensors

    def get(self, name: str) -> torch.Tensor:
        """没有量化的张量（归一化、路由、偏置等）。"""
        return self._tensor(name)

    def weight(self, name: str, rows=None, loaded: dict | None = None) -> codec.Weight:
        weight = self._weight(name, rows, loaded)
        weight.lora = tuple(self._store.adapters.get((self._index, name), ()))
        return weight

    def _weight(self, name: str, rows, loaded: dict | None) -> codec.Weight:
        packed = self._group.packed.get(name)
        if packed is None:
            return codec.make_weight(self._tensor(name if self.has(name) else f"{name}.weight", rows))
        if packed.book and name not in self._books:
            book = self._tensor(packed.book) if self.has(packed.book) else self._store.shared[packed.book]
            self._held.append(book)  # 传输流还没读完，现在释放的话主流可能马上改写这块显存
            with self._store.side():  # 码表刚发起上传，要在同一条流上接着算
                self._books[name] = codec.FORMATS[packed.kind].book(book)
            if self._store.cuda and self._books[name] is not book:  # 在传输流上分配、主流上使用：释放时要等主流用完
                self._books[name].record_stream(torch.cuda.current_stream(self._store.device))
        loaded, parts = {} if loaded is None else loaded, {}
        for what, part in packed.parts.items():
            if part.key not in loaded:
                loaded[part.key] = self._tensor(part.key, rows)
            value = loaded[part.key]
            parts[what] = value if part.columns is None else value[:, part.columns[0] : part.columns[1]]
        return codec.Weight(parts, packed.kind, self._books.get(name), packed.info)

    def experts(self, first: int, last: int) -> tuple[codec.Weight, codec.Weight]:
        loaded: dict = {}  # 有的格式把两块权重存在同一个张量里，只传一次
        return tuple(self.weight(name, (first, last), loaded) for name in checkpoint.EXPERTS)


class Store:
    def __init__(self, source, tiers: list[str], device, *, pinned_limit: int = 0, threads: int = 6, loras=()):
        self.tiers, self.device = list(tiers), torch.device(device)
        self.cuda = self.device.type == "cuda"
        layers, shared = checkpoint.read(source, len(tiers))
        self.groups = [_Group(layer) for layer in layers]
        self._shared = _Group(shared)
        self._reader = disk.Reader(threads)
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="magi2-stage")
        self._pinned_left = pinned_limit if self.cuda else 0
        self._ram: dict[int, torch.Tensor] = {}
        self._vram: dict[int, dict] = {}
        self._slots: deque = deque()
        self._queue: deque = deque()
        self._todo: deque = deque()
        self._stream = torch.cuda.Stream(self.device) if self.cuda else None
        self.shared: dict[str, torch.Tensor] = {}
        self._loras = loras  # [(文件, 强度)]
        self.adapters: dict[tuple[int, str], list[lora.Adapter]] = {}  # 很小，全部放显存

    # ------------------------------------------------------------------ 装载

    def _allocate(self, size: int) -> torch.Tensor:
        """上限以内用锁页内存（传得快），超出就用普通内存：只是搬运慢一些，结果相同。"""
        if size <= self._pinned_left:
            try:
                buffer = _aligned(size, True)
                self._pinned_left -= size
                return buffer
            except RuntimeError:
                self._pinned_left = 0  # 系统不肯再锁页，后面都用普通内存
                self._forget_error()
        return _aligned(size, False)

    def _forget_error(self) -> None:
        """锁页失败会在 CUDA 里留下一个排队的错误，不清掉的话，下一次正常计算会莫名其妙报显存不足。"""
        try:
            torch.zeros(1, device=self.device).add_(1)
            torch.cuda.synchronize(self.device)
        except RuntimeError:
            pass

    def _read(self, group: _Group, buffer: torch.Tensor) -> torch.Tensor:
        self._reader.load(group.spans, buffer.data_ptr())
        return buffer

    def _to_device(self, group: _Group, host: torch.Tensor) -> dict:
        out = {}
        for name in group.tensors:
            pieces, dtype, shape = group.locate(host, name)
            out[name] = self._gather(pieces, False).view(dtype).view(shape)
        return out

    def _gather(self, pieces: list[torch.Tensor], non_blocking: bool) -> torch.Tensor:
        out, at = torch.empty(sum(p.numel() for p in pieces), dtype=torch.uint8, device=self.device), 0
        if non_blocking and self.cuda:
            # 必须在分配之后等：cudaMallocAsync（ComfyUI 默认）的显存，要等主流执行到“分配”这一步才能用；
            # 普通分配器给的可能是主流刚用完的旧显存，也要等主流读完
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
        with self.side() if non_blocking else contextlib.nullcontext():
            for piece in pieces:
                out[at : at + piece.numel()].copy_(piece, non_blocking=non_blocking)
                at += piece.numel()
        return out

    def load(self, tick=lambda done, total: None) -> None:
        """按计划装好显存层和内存层。``tick`` 每层调用一次，可在里面检查取消。"""
        staged = [i for i in range(len(self.tiers)) if self.tiers[i] != "vram"]
        work = _aligned(max([self._shared.size] + [self.groups[i].size for i, t in enumerate(self.tiers) if t == "vram"]), False)
        self.shared = self._to_device(self._shared, self._read(self._shared, work))
        for path, strength in self._loras:
            for where, adapter in lora.load(path, strength, self.device).items():
                self.adapters.setdefault(where, []).append(adapter)
        if staged:
            size = max(self.groups[i].size for i in staged)
            self._slots.extend(self._allocate(size) for _ in range(SLOTS))  # 先分配：每一层都要经过，最该锁页
        resident = [i for i, t in enumerate(self.tiers) if t != "disk"]
        for done, i in enumerate(resident):
            tick(done, len(resident))
            group = self.groups[i]
            if self.tiers[i] == "vram":
                self._vram[i] = self._to_device(group, self._read(group, work))
            else:
                self._ram[i] = self._read(group, self._allocate(group.size))
        tick(len(resident), len(resident))

    # ------------------------------------------------------------------ 逐层取用

    def _direct(self, i: int) -> bool:
        return i in self._ram and (not self.cuda or self._ram[i].is_pinned())

    def begin(self, steps: int) -> None:
        """开始 ``steps`` 遍 0→39；提前读取只排到最后一遍为止，不多读。"""
        self._drain()
        once = [i for i in range(len(self.tiers)) if i not in self._vram and not self._direct(i)]
        self._todo.extend(once * steps)
        self._pump()

    def idle(self) -> bool:
        """排好的都用完了，下一遍之前要先 :meth:`begin`。"""
        return not self._todo and not self._queue

    def _pump(self) -> None:
        while self._slots and self._todo:
            i, slot = self._todo.popleft(), self._slots.popleft()
            self._queue.append((i, slot, self._pool.submit(self._fill, i, slot)))

    @torch.inference_mode()  # 推理模式只对当前线程有效，后台线程要自己打开
    def _fill(self, i: int, slot: torch.Tensor) -> None:
        if i in self._ram:
            slot[: self.groups[i].size].copy_(self._ram[i])
        else:
            self._read(self.groups[i], slot)

    def _drain(self) -> None:
        self._todo.clear()
        while self._queue:
            _, slot, job = self._queue.popleft()
            job.exception()
            self._slots.append(slot)
        if self.cuda:
            self._stream.synchronize()

    def layer(self, i: int):
        return _Use(self, i)

    def upload(self, pieces: list[torch.Tensor], dtype, shape) -> torch.Tensor:
        # 在主流上分配、在传输流上写入
        return self._gather(pieces, True).view(dtype).view(shape)

    def side(self):
        return torch.cuda.stream(self._stream) if self.cuda else contextlib.nullcontext()

    def fetch(self, load):
        """发起一批上传，立刻返回；用之前要经过 :meth:`ready`。"""
        if not self.cuda:
            return load(), None
        return load(), self._stream.record_event()

    def ready(self, handle):
        value, event = handle
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)
        return value

    # ------------------------------------------------------------------ 释放

    def close(self) -> None:
        self._drain()
        self._pool.shutdown(wait=True)
        self._reader.close()
        self._slots.clear()
        self._ram.clear()
        self._vram.clear()
        self.shared = {}
        self.adapters = {}
        release = getattr(torch._C, "_host_emptyCache", None)
        if self.cuda and release is not None:
            release()  # PyTorch 会把释放的锁页内存留着备用，这里要真正还给系统


class _Use:
    """``with store.layer(i) as layer``：离开时等传输做完，再把缓冲区交还给后台线程。"""

    def __init__(self, store: Store, i: int):
        self.store, self.i, self.slot = store, i, None

    def __enter__(self) -> Layer:
        s = self.store
        if self.i in s._vram:
            return Layer(s, self.i, None, s._vram[self.i])
        if s._direct(self.i):
            return Layer(s, self.i, s._ram[self.i], None)
        if not s._queue or s._queue[0][0] != self.i:
            raise RuntimeError("层的取用顺序不对")
        _, self.slot, job = s._queue.popleft()
        try:
            job.result()
        except BaseException:
            s._slots.append(self.slot)
            raise
        return Layer(s, self.i, self.slot, None)

    def __exit__(self, *_):
        if self.slot is not None:
            if self.store.cuda:
                self.store._stream.synchronize()
            self.store._slots.append(self.slot)
            self.store._pump()

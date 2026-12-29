"""Reads safetensors files tensor by tensor. Kept apart from the kernels, so that the checks also run where those cannot be loaded."""
import json
import os
import struct

import torch

TYPES = {"F32": torch.float32, "I8": torch.int8, "I16": torch.int16, "U8": torch.uint8, "BF16": torch.bfloat16, "F16": torch.float16, "F8_E4M3": torch.float8_e4m3fn}


class SafeFile:
    """The tensors of a safetensors file, read one by one."""
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 100 << 20:
                raise ValueError(f"{path} is not a safetensors file")
            header = json.loads(f.read(n))
        self.at = {key: (v["dtype"], v["shape"], 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
                   for key, v in header.items() if key != "__metadata__"}
        self.end = max((at + size for _, _, at, size in self.at.values()), default=0)
        self.bytes = sum(size for *_, size in self.at.values())
        self.complete = os.path.getsize(path) >= self.end

    def tensor(self, key):
        """One small tensor, in the usual way."""
        dtype, shape, offset, size = self.at[key]
        with open(self.path, "rb") as f:
            f.seek(offset)
            data = f.read(size)
        if len(data) < size:
            raise OSError(f"{self.path} ends too early. Download the file again.")
        return torch.frombuffer(bytearray(data), dtype=TYPES[dtype]).view(shape)

    def row(self, key, i):
        """Row i of a matrix."""
        dtype, shape, offset, size = self.at[key]
        with open(self.path, "rb") as f:
            f.seek(offset + i * (size // shape[0]))
            return torch.frombuffer(bytearray(f.read(size // shape[0])), dtype=TYPES[dtype])

    def load(self, device, check=lambda: None, block=256 << 20, part=2 << 20, keys=None, place=None):
        """The tensors in `keys` (or all) on the card, or where place(key) says, in one pass over the file: many direct reads at once into one half of a small locked buffer, while the
        other half goes to the card. Several times quicker than one thread, and nothing stays in RAM. `check` may raise to stop."""
        from . import loader as L
        lib, (fd, _), size = L.library(), L.open_direct(self.path), os.path.getsize(self.path)
        memory, reads, whole = None, L.Reads(lib, [fd], L.THREADS), size // L.PAGE * L.PAGE     # direct reads end at a whole page
        order, tensors, n = sorted(self.at if keys is None else keys, key=lambda key: self.at[key][2]), {}, 0
        try:
            memory = L.Memory(2 * block, device)

            def ask(turn):
                begin, end = blocks[turn] * block, min(whole, (blocks[turn] + 1) * block)
                reads.submit([(at, min(part, end - at), memory.address + turn % 2 * block + at - begin) for at in range(begin, end, part)])

            def took(i, half):
                reads.wait()
                if whole < size and whole // block == i:                                        # the few bytes after the last whole page
                    with open(self.path, "rb") as f:
                        f.seek(whole)
                        rest, start = f.read(), half + whole - i * block
                        memory.data[start:start + len(rest)] = torch.frombuffer(bytearray(rest), dtype=torch.uint8)
            blocks = sorted({i for key in order for i in range(self.at[key][2] // block, (self.at[key][2] + max(1, self.at[key][3]) - 1) // block + 1)})
            if blocks:
                ask(0)
            for turn, i in enumerate(blocks):
                check()
                if turn + 1 < len(blocks):
                    ask(turn + 1)
                half = turn % 2 * block
                took(i, half)
                while n < len(order):
                    dtype, shape, offset, length = self.at[order[n]]
                    if order[n] not in tensors:
                        tensors[order[n]] = torch.empty(length, dtype=torch.uint8, device=device) if place is None else place(order[n])
                    a, b = max(offset, i * block), min(offset + length, (i + 1) * block)
                    if a < b:
                        tensors[order[n]][a - offset:b - offset].copy_(memory.data[a - i * block + half:b - i * block + half])
                    if offset + length > (i + 1) * block:                                       # goes on in the next block
                        break
                    tensors[order[n]] = tensors[order[n]].view(TYPES[dtype]).view(shape)
                    n += 1
        finally:
            reads.drain()                                                                       # the threads write into the memory until then
            if memory is not None:
                memory.close()
            L.forget(fd)
            L.close_file(fd)
        return Tensors(tensors)


class Tensors:
    """What load() read. Every tensor is handed out once, so that nothing is kept twice."""
    def __init__(self, tensors):
        self.tensor = tensors.pop

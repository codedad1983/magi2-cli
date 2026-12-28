"""Read contiguous tiles of one MAGI-2 safetensors shard at a time."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open


@dataclass(frozen=True)
class Swap:
    experts_per_batch: int = 16
    token_chunk: int = 512
    prefetch: bool = True
    fast_grouped_mm: bool = True

    def __post_init__(self):
        if not 1 <= self.experts_per_batch <= 128 or self.token_chunk < 1:
            raise ValueError("Invalid expert batch or token chunk size")


def inspect_checkpoint(root, layers=40):
    """Validate all file references up front without reading tensor payloads."""
    root = Path(root)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Missing {index}. Download a complete MAGI-2 model folder.")
    keys = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    files = []
    for i in range(-1, layers):
        prefix = "block.layers.%d." % i
        names = {path for k, path in keys.items() if k.startswith(
            ("pre_adapter.", "post_adapter.") if i == -1 else prefix)}
        if len(names) != 1:
            raise ValueError(f"Expected one shard for {'adapters' if i < 0 else prefix}, found {len(names)}")
        name, = names
        if not name.endswith(".safetensors") or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid MAGI-2 shard filename {name}")
        file = root / name
        if not file.is_file():
            raise FileNotFoundError(f"Incomplete MAGI-2 download, missing {file}")
        # A partial download should fail before Qwen or a denoising pass runs.
        with safe_open(file, framework="pt", device="cpu") as f:
            if set(f.keys()) != {k for k, v in keys.items() if v == name}:
                raise ValueError(f"Shard and index disagree for {name}")
        files.append(file)
    return files


@lru_cache(maxsize=8)
def _hadamard(device, dtype):
    h = 1 - 2 * torch.eye(4, device="cpu").flip(1)
    h = torch.kron(h, h)
    return (torch.kron(h, h) / 16).to(device=device, dtype=dtype)


def rotate(x):
    """ConvRot is orthogonal. Rotate the much smaller input instead of the weights."""
    return torch.mm(x.reshape(-1, 256), _hadamard(x.device, x.dtype)).view_as(x)


@lru_cache(maxsize=8)
def _levels(device):
    mag = (0., .5, 1., 1.5, 2., 3., 4., 6.)
    return torch.tensor(mag + tuple(-v for v in mag), device=device, dtype=torch.float32)


AUX = {
    "int8_tensorwise": ("weight_scale",),
    "convrot_w4a4": ("weight_scale",),
    "asym_w4a8_int8": ("weight_s_rel", "weight_s_channel", "weight_codebook"),
    "nvfp4": ("weight_scale", "weight_scale_2"),
    "bf16": (),
}


def unpack(fmt, data):
    """Return dense BF16 in the stored basis. Expert dimensions are preserved."""
    q, *aux = data
    if fmt == "bf16":
        return q
    if fmt == "int8_tensorwise":
        return (q.float() * aux[0]).bfloat16()
    if fmt == "convrot_w4a4":
        v = torch.stack(((q << 4) >> 4, q >> 4), -1).flatten(-2)
        return v.float().mul_(aux[0].unsqueeze(-1)).bfloat16()
    if fmt == "nvfp4":
        tiles, scale = aux
        rows, cols = tiles.shape[-2:]
        s = tiles.view(torch.uint8).reshape(-1, rows // 128, cols // 4, 32, 4, 4)
        s = s.permute(0, 1, 4, 3, 2, 5).reshape(-1, rows, cols).view(torch.float8_e4m3fn)
        s = s.float().mul_(scale.reshape(-1, 1, 1))
        codes = torch.stack((q >> 4, q & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), _levels(q.device)[:, None])
        return v.view(*s.shape, 16).mul_(s[..., None]).reshape(*q.shape[:-1], -1).bfloat16()
    if fmt == "asym_w4a8_int8":
        relative, channel, lut = aux
        codes = torch.stack((q & 15, (q >> 4) & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), lut[:, None]).view(*relative.shape, 16)
        v.mul_(relative.float()[..., None]).round_().clamp_(-127, 127)
        return v.flatten(-2).mul_(channel[..., None]).bfloat16()
    raise ValueError(f"Unsupported MAGI-2 format {fmt}")


class Matrix:
    """Readers refer to a live CPU memory map. Slices select rows or whole experts."""
    def __init__(self, handle, key, shape):
        self.shape = tuple(shape)
        self.bank = len(shape) == 3
        prefix = key if self.bank else key.removesuffix(".weight")
        meta = prefix + ".comfy_quant"
        if meta in handle.keys():
            cfg = json.loads(bytes(handle.get_tensor(meta).tolist()))
            self.fmt = cfg["format"]
            if self.fmt not in AUX or cfg.get("convrot_groupsize", 256) != 256:
                raise ValueError(f"Unknown MAGI-2 quantization for {key}: {cfg}")
            if self.bank and cfg["num_experts"] != shape[0]:
                raise ValueError(f"Incorrect expert count in {key}")
            names = [prefix + "." + s for s in ("weight", *AUX[self.fmt])]
        else:
            self.fmt = "bf16"
            names = [key]
        self.parts = [handle.get_tensor(name) for name in names]
        packed = self.fmt in ("nvfp4", "convrot_w4a4", "asym_w4a8_int8")
        expected = (*self.shape[:-1], self.shape[-1] // (2 if packed else 1))
        if tuple(self.parts[0].shape) != expected:
            raise ValueError(f"Incorrect shape in {key}: expected {expected}")
        self.rotated = self.fmt in ("convrot_w4a4", "int8_tensorwise", "asym_w4a8_int8")

    def read(self, begin, end, pin=False):
        result = []
        for i, t in enumerate(self.parts):
            shared = (self.fmt == "asym_w4a8_int8" and i == 3) or (
                self.fmt == "nvfp4" and i == 2 and not self.bank)
            part = t if shared else t[begin:end]
            result.append(part.pin_memory() if pin else part)
        return result

    def materialize(self, start, end, device):
        # Bound peak scratch for the large dense GLUs. All projection widths
        # and modality boundaries in MAGI-2 align with the NVFP4 scale tiles.
        k = self.shape[-1]
        rows = max(128, (16 * 1024**2 // k // 128) * 128)
        out = torch.empty((end - start, k), device=device, dtype=torch.bfloat16)
        for pos in range(start, end, rows):
            stop = min(end, pos + rows)
            data = [v.to(device) for v in self.read(pos, stop)]
            out[pos-start:stop-start].copy_(unpack(self.fmt, data))
        return out

    def apply(self, x, start, end):
        w = self.materialize(start, end, x.device)
        return torch.nn.functional.linear(rotate(x) if self.rotated else x, w)


def staged_banks(gate, down, spans, prefetch):
    """Overlap the next mmap read and pinned staging copy with this batch's GEMMs."""
    def read(span):
        a, b = span
        return gate.read(a, b, prefetch), down.read(a, b, prefetch)
    if not prefetch:
        for span in spans:
            yield read(span)
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-read") as pool:
        it = iter(spans)
        pending = pool.submit(read, next(it))
        for span in it:
            current = pending.result()
            pending = pool.submit(read, span)
            yield current
            del current
        yield pending.result()

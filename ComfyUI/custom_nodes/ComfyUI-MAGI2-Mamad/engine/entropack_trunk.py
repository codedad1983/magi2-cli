"""EntroPack's non-expert tensors, in the form used by model.Layer and trunk.Shuttle."""
from functools import lru_cache
import math

import torch

from .files import Tensors, check_full


@lru_cache(None)
def _rotation(device):
    # Same orthogonal transform as _had in kernels/triton_src.py.
    h = .5 - torch.eye(4, dtype=torch.float32).flip(1)
    h = torch.kron(h, h)
    return torch.kron(h, h).to(device)


def rotate_int8(w):
    """Weights in the original basis -> INT8 in the activation basis, with a scale per row."""
    width = w.shape[-1]
    matrix = w.reshape(-1, width)
    codes = torch.empty(matrix.shape, device=w.device, dtype=torch.int8)
    scales = torch.empty(len(matrix), device=w.device, dtype=torch.float32)
    rows = max(1, (8 << 20) // width)                    # bound scratch even for the three-modality dense layers
    for i in range(0, len(matrix), rows):
        x = matrix[i:i + rows].reshape(-1, 256).float()
        y = (x @ _rotation(w.device)).view(-1, width)
        scale = y.abs().amax(1).clamp_min_(1e-30).div_(127)
        scales[i:i + rows] = scale
        codes[i:i + rows] = y.div_(scale[:, None]).round_().clamp_(-127, 127)
    return codes.view(w.shape), scales.view(w.shape[:-1])


class Trunk:
    """Expose raw tensors unchanged and each compressed matrix as .weight and .weight_scale."""
    entropack = True

    def __init__(self, path):
        from .entropack import Files
        self.path, self.file, self.complete = str(path), Files(path), True
        self.at, self.sources = {}, {}
        for key, info in self.file.meta.items():
            if ".moe_mlp.W_" in key:
                continue
            if info.get("kind") == "raw":
                dtype, shape, at, size = self.file.at.get(key, (None, None, 0, 0))
                if dtype != "F32" or shape != info.get("orig_shape", shape) or size != 4 * math.prod(shape):
                    raise ValueError(f"{path} has an invalid raw tensor for {key}.")
                self.at[key] = dtype, shape, at, size
                self.sources[key] = key
                continue
            chunks = info.get("chunks", [])
            shape = info.get("orig_shape", [])
            slab = key + ".ep_slab_000"
            if (info.get("kind") != "linear_entropack" or not isinstance(shape, list) or len(shape) != 2
                    or not all(type(d) is int and d > 0 for d in shape) or shape[1] % 256 or math.prod(shape) > 98304 * 6144
                    or not isinstance(chunks, list) or len(chunks) != 1 or not isinstance(chunks[0], dict)
                    or chunks[0].get("dtype") != "bfloat16"
                    or shape != chunks[0].get("shape") or slab not in self.file.at
                    or self.file.at[slab][0] != "U8" or self.file.at[slab][1] != [chunks[0].get("bytes")]
                    or self.file.at[slab][3] != chunks[0].get("bytes")):
                raise ValueError(f"{path} has an invalid EntroPack matrix for {key}.")
            rows, width = shape
            at = self.file.at[slab][2]
            self.at[key] = "I8", shape, at, rows * width
            self.at[key + "_scale"] = "F32", [rows], at, rows * 4
            self.sources[key] = self.sources[key + "_scale"] = slab
        for part in self.file.parts:
            check_full(part.path, {key: part.at[key][2:] for key in self.sources.values() if key in part.at})

    def _prepare(self, sources):
        from .entropack import prepare
        prepare([p.path for p in self.file.parts],
                ((self.file.at[s][2], self.file.meta[s.split(".ep_slab_")[0]]["chunks"][0])
                 for s in sources if s.endswith(".ep_slab_000")))

    def _make(self, source, payload):
        key, sep, _ = source.partition(".ep_slab_")
        if not sep:
            return {key: payload}
        from .entropack import decode_matrix
        info = self.file.meta[key]["chunks"][0]
        codes, scales = decode_matrix(payload, info["shape"], info)
        return {key: codes, key + "_scale": scales}

    def tensor(self, key):
        source = self.sources[key]
        self._prepare([source])
        payload = self.file.tensor(source)
        if key != source and torch.cuda.is_available():
            payload = payload.cuda()
        return self._make(source, payload)[key].cpu()

    def load(self, device, check=lambda: None, keys=None, place=None, most=512 << 20):
        """Read a slab only once even when both its weights and scales are requested."""
        wanted = self.at if keys is None else set(keys)
        order = sorted({self.sources[key] for key in wanted}, key=lambda s: self.file.at[s][2])
        self._prepare(order)
        tensors, group, size = {}, [], 0
        for source in order:
            group.append(source)
            size += self.file.at[source][3]
            if size < most and source != order[-1]:
                continue
            got = self.file.load(device, check, group)
            for s in group:
                for key, value in self._make(s, got.pop(s)).items():
                    if key in wanted:
                        if place is None:
                            tensors[key] = value
                        else:
                            tensors[key] = place(key)
                            tensors[key].copy_(value.contiguous().view(-1).view(torch.uint8))
                del value
            group, size = [], 0
        return Tensors(tensors)

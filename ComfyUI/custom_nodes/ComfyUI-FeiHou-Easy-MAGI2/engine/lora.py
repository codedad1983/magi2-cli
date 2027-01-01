"""LoRA：在线性层的输出上加增量 (x·Aᵀ)·Bᵀ·强度，不改动压缩的权重，所以任何量化格式都能用。

增量用的是没有旋转过的输入（见 codec 里的 rotated）。文件里每个线性层有
lora_A [秩, 输入]、lora_B [输出, 秩]；按模态分三套权重的层，前面多一维 [3, ...]。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from . import checkpoint

_KEY = re.compile(r"(.+)\.(lora_A|lora_B|alpha)(?:\.weight)?$")
_FROM_HIDDEN = ("linear_qkv", "gate_up_proj", "split_linear")  # 输入宽度等于 hidden 的层
TARGETS = {"attention.linear_qkv", "attention.linear_proj", *(f"mlp.{n}" for n in (
    "gate_up_proj", "down_proj", "split_linear", "merge_linear", "shared_gate_up_proj", "shared_down_proj",
    "modality_gate_up_proj", "modality_down_proj"))}


# DMD2 加速 LoRA 的 v3、v4 在首尾这几层会带来彩色斑点；作者后来重发的文件已去掉，同名的旧文件还有
STAINS, EDGES = re.compile(r"dmd2_v[34]", re.I), {0, 1, 38, 39}


@dataclass(frozen=True)
class Adapter:
    a: torch.Tensor
    b: torch.Tensor
    scale: float

    def delta(self, x: torch.Tensor, modality: int, out_features: int) -> torch.Tensor:
        a, b = (t[modality] if t.dim() == 3 else t for t in (self.a, self.b))
        if b.shape[0] != out_features:  # 三种模态共用 A，各自的 B 上下接在一起
            b = b[modality * out_features : (modality + 1) * out_features]
        return F.linear(F.linear(x.to(a.dtype), a), b) * self.scale


def _open(path):
    from safetensors import safe_open

    return safe_open(str(path), framework="pt", device="cpu")


def _index(file, path) -> dict[tuple[int, str], dict[str, str]]:
    """(第几层, 线性层的名字) -> {lora_A / lora_B / alpha: 张量名}。"""
    found: dict = {}
    for key in file.keys():
        match = _KEY.match(key)
        where = match and checkpoint.LAYER.search(match[1])
        if not where:
            raise ValueError(f"{Path(path).name} 不是 MAGI-2 正式版的 LoRA：不认识 {key}")
        found.setdefault((int(where[1]), where[2]), {})[match[2]] = key
    if not found:
        raise ValueError(f"{Path(path).name} 里没有 LoRA 权重")
    return found


def _rows(group: checkpoint.Group, name: str) -> int | None:
    """主模型里这个线性层有多少行（输出宽度 × 几套权重）；没有这一层返回 None。"""
    packed = group.packed.get(name)
    key = next(iter(packed.parts.values())).key if packed else f"{name}.weight"
    return group.entries[group.tensors[key][0]].shape[0] if key in group.tensors else None


def check(path, groups: list[checkpoint.Group], hidden: int) -> int:
    """只读文件头，核对 LoRA 和主模型对得上，返回涉及多少个线性层。对不上就报错，不会悄悄跳过。"""
    name = Path(path).name
    with _open(path) as file:
        found = _index(file, path)
        for (layer, target), keys in found.items():
            where = f"第 {layer} 层 {target}"
            if "lora_A" not in keys or "lora_B" not in keys:
                raise ValueError(f"{name} 的 {where} 缺少一半权重，可能没下载完整")
            if target not in TARGETS:
                raise ValueError(f"{name} 改动了 {where}，本节点暂不支持这种层的 LoRA")
            a, b = (tuple(file.get_slice(keys[k]).get_shape()) for k in ("lora_A", "lora_B"))
            rows = _rows(groups[layer], target) if layer < len(groups) else None
            sets = a[0] if len(a) == 3 else 1
            fits = (
                rows is not None and len(a) == len(b) in (2, 3) and a[-2] == b[-1] and sets in (1, 3)
                and (len(b) == 2 or b[0] == sets)
                and rows in ((sets * b[-2],) if sets == 3 else (b[-2], 3 * b[-2]))
                and (not target.endswith(_FROM_HIDDEN) or a[-1] == hidden)
            )
            if not fits:
                raise ValueError(f"{name} 和主模型对不上（{where}）。它可能是给别的模型训练的，例如 MAGI-2 preview")
    return len(found)


def load(path, strength: float, device) -> dict[tuple[int, str], Adapter]:
    out = {}
    skip = EDGES if STAINS.search(Path(path).name) else ()
    with _open(path) as file:
        shared = (file.metadata() or {}).get("lora_alpha")
        for where, keys in _index(file, path).items():
            if where[0] in skip:
                continue
            a, b = (file.get_tensor(keys[k]).to(device, torch.bfloat16) for k in ("lora_A", "lora_B"))
            rank = a.shape[-2]
            alpha = float(file.get_tensor(keys["alpha"])) if "alpha" in keys else float(shared or rank)
            out[where] = Adapter(a, b, strength * alpha / rank)
    return out

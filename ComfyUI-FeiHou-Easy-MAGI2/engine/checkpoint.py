"""认出各种 MAGI-2 权重文件，整理成同一种描述；专家和骨干分开发布的版本在这里拼到一起。

只看文件头里的名字、形状和说明，不读权重。不认识的格式、缺的配套文件直接报错，不猜。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import disk
from .codec import FORMATS, ROTATE

EXPERTS = ("mlp.moe_mlp.W_gate_up", "mlp.moe_mlp.W_down")
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
MARK = ".comfy_quant"

# comfy_quant 里写的格式 -> 必须有的张量（码表和标量缩放另算）
_COMFY = {
    "qtip_tcq_2bit": ("weight", "weight_s_rel", "weight_s_channel"),
    **{k: ("weight", "weight_s_rel", "weight_s_channel") for k in ("w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8")},
    "int8_tensorwise": ("weight", "weight_scale"),
    "convrot_w4a4": ("weight", "weight_scale"),
    "nvfp4": ("weight", "weight_scale", "weight_scale_2"),
}
_BOOKS = ("weight_codebook_qtip", "weight_codebook")
_RBA = re.compile(r"(.+)\.part_(\d+)\.(qweight|scales_swizzled)$")
_LF = re.compile(r"(.+\.W_(?:gate_up|down))\.(codes|s_rel|s_channel)_(ternary|2bit|res2bit)$")
_TREE = re.compile(r"mlp\.moe_mlp\.(experts|W_gate_up|W_down)\.(codes|scale|mix)_([124])bit$")
_G64 = re.compile(r"(.+)\.int4_(\d+)\.(q|scale|left|right|inv)$")


# --------------------------------------------------------------------------- 由哪些文件组成


@dataclass(frozen=True)
class Model:
    """一个可以运行的模型：(路径, 取哪些部分)。部分：all 全部 / experts 只要专家 / backbone 只要其余部分。"""

    parts: tuple

    @property
    def main(self) -> Path:
        return self.parts[0][0]

    @property
    def stamp(self) -> tuple:
        return tuple((str(f), s.st_size, s.st_mtime_ns, take) for p, take in self.parts
                     for f in disk.model_files(p) for s in [f.stat()])


def as_model(source) -> Model:
    return source if isinstance(source, Model) else Model(((Path(source), "all"),))


def is_expert(name: str) -> bool:
    return (".moe_mlp." in name and ".router." not in name) or name.startswith("table_")


@dataclass(frozen=True)
class Contents:
    """一份文件里有什么：专家的精度部分，以及有没有骨干（注意力、路由、输入输出层等）。"""

    experts: frozenset
    backbone: bool

    @property
    def base(self) -> str:
        """自己只是“加细”用的残差时，还需要哪一种 2bit 基础文件。"""
        if "res2bit" in self.experts and "2bit" not in self.experts:
            return "2bit"
        if "tree4" in self.experts and "tree2" not in self.experts:
            return "tree2"
        return ""


def contents(path: Path) -> Contents:
    experts, backbone = set(), False
    for name in disk.tensor_names(path):
        if not is_expert(name):
            backbone = backbone or "attention.linear_qkv" in name
        elif match := _LF.search(name):
            experts.add(match[3])
        elif match := re.search(r"\.codes_([124])bit$", name):
            experts.add(f"tree{match[1]}")
        elif not re.search(r"\.(scale|mix)_[124]bit$|^table_", name):
            experts.add("full")
    return Contents(frozenset(experts), backbone)


# --------------------------------------------------------------------------- 张量描述


@dataclass(frozen=True)
class Part:
    """压缩权重的一个组成张量。``columns``：只取每行的这一段字节（两块权重存在同一个张量里时用）。"""

    key: str
    columns: tuple | None = None


@dataclass
class Packed:
    kind: str
    parts: dict[str, Part]
    book: str | None = None  # 码表张量；可能在这一层里，也可能全模型共用
    info: dict = field(default_factory=dict)


@dataclass
class Group:
    """一层（或首尾适配器）。``tensors``：张量 -> 依次拼接的文件条目名。"""

    entries: dict[str, disk.Entry]
    tensors: dict[str, tuple]
    packed: dict[str, Packed]


def _parse(name: str, entry: disk.Entry) -> dict:
    info = json.loads(disk.read_small(entry))
    kind = info.get("format")
    if kind not in _COMFY:
        raise ValueError(f"暂不支持这种量化格式：{kind}（{name}）")
    if info.get("convrot_groupsize", ROTATE) != ROTATE:
        raise ValueError(f"暂不支持旋转分组 {info['convrot_groupsize']}（{name}）")
    if kind == "qtip_tcq_2bit" and [info.get(f"trellis_{k}") for k in "lvr"] != [10, 2, 2]:
        raise ValueError(f"暂不支持这种 QTIP 参数：{info}")
    return info


def _need(where: str, have, wanted) -> None:
    missing = [w for w in wanted if w not in have]
    if missing:
        raise ValueError(f"模型文件缺少 {where} 的 {'、'.join(missing)}，可能没下载完整")


def describe(entries: dict[str, disk.Entry]) -> Group:
    """把一层里的条目整理成统一描述；只保留真正用得到的条目。"""
    packed, tensors, left = {}, {}, dict(entries)

    for mark in [n for n in entries if n.endswith(MARK)]:
        name = mark[: -len(MARK)]
        info = _parse(name, left.pop(mark))
        kind = info["format"]
        parts, book = {}, None
        for suffix in _COMFY[kind]:
            key = f"{name}.{suffix}"
            _need(name, left, [key])
            entry = left.pop(key)
            tensors[key] = (key,)
            if entry.shape in ((), (1,)):
                book = key  # 整个矩阵共用一个数，不能按行切
            else:
                parts[suffix] = Part(key)
        for suffix in _BOOKS:
            if f"{name}.{suffix}" in left:
                book = f"{name}.{suffix}"
                left.pop(book)
                tensors[book] = (book,)
        if kind == "qtip_tcq_2bit":
            _need(name, tensors, [f"{name}.weight_codebook_qtip"])
        extra = {"rotated": bool(info.get("convrot"))} if kind == "int8_tensorwise" else {}
        packed[name] = Packed(kind, parts, book, extra)

    def split(pattern, kind, wanted):
        """分成多段存放的专家，按编号接起来。"""
        found: dict[str, dict] = {}
        for entry in [n for n in left if pattern.match(n)]:
            name, number, what = pattern.match(entry).groups()
            found.setdefault(name, {}).setdefault(what, {})[int(number)] = entry
            left.pop(entry)
        for name, fields in found.items():
            _need(name, fields, wanted)
            parts = {}
            for what, pieces in fields.items():
                if sorted(pieces) != list(range(len(fields[wanted[0]]))):
                    raise ValueError(f"模型文件缺少 {name} 的部分分段，可能没下载完整")
                parts[what] = Part(f"{name}.{what}")
                tensors[f"{name}.{what}"] = tuple(pieces[i] for i in sorted(pieces))
            packed[name] = Packed(kind, parts)

    split(_RBA, "rba_nvfp4", ("qweight", "scales_swizzled"))
    split(_G64, "group64_int4", ("q", "scale"))

    planes: dict[str, set] = {}
    for entry in [n for n in left if _LF.match(n)]:
        planes.setdefault(_LF.match(entry)[1], set()).add(_LF.match(entry)[3])
    for name, have in planes.items():
        kind, used = ("lf_4bit", ("2bit", "res2bit")) if "res2bit" in have else (
            ("lf_2bit", ("2bit",)) if "2bit" in have else ("lf_ternary", ("ternary",)))
        parts = {}
        for key in [f"{what}_{plane}" for plane in used for what in ("codes", "s_rel", "s_channel")]:
            _need(name, left, [f"{name}.{key}"])
            parts[key] = Part(f"{name}.{key}")
            tensors[f"{name}.{key}"] = (f"{name}.{key}",)
        packed[name] = Packed(kind, parts)
    left = {n: e for n, e in left.items() if not _LF.match(n)}

    tree = {m.groups(): n for n in left if (m := _TREE.match(n))}
    if tree:
        bits = max(int(k[2]) for k in tree)
        codes = [("experts", "codes", str(b)) for b in ((2, 4) if bits == 4 else (bits,))]
        shapes = {}
        for name in EXPERTS:
            key = tree.get((name.rsplit(".", 1)[1], "scale", str(bits)))
            _need(name, left, [key or f"{name}.scale_{bits}bit"])
            shapes[name] = left[key].shape
        _need("专家", tree, codes)
        width = left[tree[codes[0]]].shape[1]  # 每个专家：先 W_gate_up，再 W_down
        up, down = (shapes[n][1] for n in EXPERTS)
        # up 行 × d 列 + d 行 × (up/2) 列
        columns = {EXPERTS[0]: down, EXPERTS[1]: up // 2}
        per = 1 if bits == 1 else 2
        sizes = [shapes[n][1] * columns[n] * per // 8 for n in EXPERTS]
        if sum(sizes) != width:
            raise ValueError("专家编号的长度和缩放对不上，文件可能损坏")
        spans = {EXPERTS[0]: (0, sizes[0]), EXPERTS[1]: (sizes[0], width)}
        for name in EXPERTS:
            short = name.rsplit(".", 1)[1]
            keys = {"scale": tree[(short, "scale", str(bits))], "codes": tree[codes[0]]}
            if bits == 4:
                _need(name, tree, [(short, "mix", "4")])
                keys |= {"codes_more": tree[codes[1]], "mix": tree[(short, "mix", "4")]}
            packed[name] = Packed(f"tree_{bits}bit", {k: Part(v, spans[name] if k.startswith("codes") else None)
                                                      for k, v in keys.items()}, f"table_{bits}bit", {"columns": columns[name]})
            tensors.update({v: (v,) for v in keys.values()})
        left = {n: e for n, e in left.items() if not _TREE.match(n)}

    tensors.update({n: (n,) for n in left})
    used = {n for names in tensors.values() for n in names}
    return Group({n: e for n, e in entries.items() if n in used}, tensors, packed)


# --------------------------------------------------------------------------- 整个模型


def read(source, count: int) -> tuple[list[Group], Group]:
    """(每层的描述, 首尾共用部分的描述)。"""
    layers: list[dict] = [{} for _ in range(count)]
    shared: dict[str, disk.Entry] = {}
    for path, take in as_model(source).parts:
        for name, entry in disk.read_index(path).items():
            if take != "all" and is_expert(name) != (take == "experts"):
                continue
            match = LAYER.search(name)
            if match and int(match[1]) >= count:
                raise ValueError(f"模型应有 {count} 层，文件里不止这些：{path}")
            if match:
                layers[int(match[1])][match[2]] = entry
            elif not name.startswith("error_"):  # 只是制作者附带的误差统计
                shared[name] = entry
    where = as_model(source).main
    if any("mhc_alpha_pre_attn" in layer for layer in layers):
        raise ValueError(f"这是 MAGI-2 preview（上一代），网络结构不同，本节点只支持 MAGI-2 正式版：{where}")
    groups = [describe(layer) for layer in layers]
    if not all(layers) or not any("pre_adapter" in n for n in shared):
        raise ValueError(f"这个文件不是完整的 MAGI-2 模型，可能选错了：{where}")
    for i, group in enumerate(groups):
        if "mlp.moe_mlp.router.weight" in group.tensors:
            _need(f"第 {i} 层", group.tensors | group.packed, EXPERTS)
        elif any(is_expert(f".{n}") for n in group.tensors):
            raise ValueError(f"第 {i} 层只有专家，没有骨干部分：{where}")
    return groups, describe(shared)


def label(groups: list[Group]) -> str:
    """给人看的格式说明，例如“专家 QTIP 2bit，其余 INT4 ConvRot”。"""

    def names(wanted):
        kinds = []
        for group in groups:
            for name in group.tensors.keys() | group.packed.keys():
                if name in group.packed and (name in EXPERTS) == wanted:
                    kinds.append(group.packed[name].kind)
                elif wanted and name in EXPERTS or not wanted and name in ("attention.linear_qkv.weight",):
                    if name.removesuffix(".weight") not in group.packed:
                        kinds.append("bf16")
        return "+".join(FORMATS[k].label for k in sorted(set(kinds)))

    experts, rest = names(True), names(False)
    return experts if experts == rest else f"专家 {experts}，其余 {rest}"

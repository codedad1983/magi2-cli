"""权重解码：权重在硬盘、内存、显存里始终保持文件原来的压缩形式，用到时才在显卡上展开成 bf16。

FORMATS 列出了支持的全部格式。每个解码函数接收同一批行的各个张量，返回 [..., 行, 列] 的 bf16。
标着 rotated 的格式，权重在“旋转”过的基底里：W_rot = W·H，H 是 256 阶正交对称的 Hadamard 矩阵，
所以 x·Wᵀ = (x·H)·W_rotᵀ，旋转输入即可，不必把权重转回来。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

BF = torch.bfloat16
ROTATE = 256
ROW_STEP = 4096  # 需要 fp32 中间结果的格式分批展开，免得一次占几 GB
_cache: dict = {}


def _once(key, build):
    if key not in _cache:
        _cache[key] = build()
    return _cache[key]


def _hadamard(device, dtype) -> torch.Tensor:
    def build():
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=dtype, device=device)
        h16 = torch.kron(h4, h4)
        return torch.kron(h16, h16) / 16

    return _once(("rotate", str(device), dtype), build)


def rotate(x: torch.Tensor) -> torch.Tensor:
    """x·H（最后一维按 256 分组）。H 的元素都是 ±1/16，bf16 能精确表示。"""
    return (x.unflatten(-1, (-1, ROTATE)) @ _hadamard(x.device, x.dtype)).flatten(-2)


# --------------------------------------------------------------------------- 公用零件


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def _lookup(codes: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """table [K, n] bf16：每个字节查出 n 个数，[..., B] -> [..., B * n]。"""
    codes, n = _bytes(codes), table.shape[1]
    packed = {2: torch.int32, 4: torch.int64}.get(n)
    if packed:  # n 个 bf16 合成一个整数搬，快得多
        out = table.contiguous().view(packed).flatten().index_select(0, codes.int().flatten()).view(BF)
    else:
        out = table.index_select(0, codes.int().flatten())
    return out.reshape(*codes.shape[:-1], codes.shape[-1] * n)


def _table(name: str, device, digits: int, levels: list[float], high_first: bool = False) -> torch.Tensor:
    """一个字节装 ``digits`` 个编号（低位在前）时的展开表。"""

    def build():
        base, count = len(levels), len(levels) ** digits
        byte = torch.arange(count, device=device)
        order = range(digits - 1, -1, -1) if high_first else range(digits)
        return torch.tensor(levels, dtype=BF, device=device)[torch.stack([byte // base**i % base for i in order], 1)]

    return _once((name, str(device)), build)


def _scaled(values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """values [..., N, K] 每 K/G 列乘一个缩放 scale [..., N, G]（就地）。"""
    grouped = values.view(*scale.shape, -1)
    return grouped.mul_(scale.to(BF)[..., None]).flatten(-2)


def _by_rows(parts: dict, width: int, decode) -> torch.Tensor:
    """把 [..., N, *] 摊平成行，分批交给 ``decode``。"""
    lead = parts["weight"].shape[:-1]
    flat = {k: t.reshape(-1, t.shape[-1]) for k, t in parts.items()}
    rows = flat["weight"].shape[0]
    out = torch.empty(rows, width, dtype=BF, device=flat["weight"].device)
    for start in range(0, rows, ROW_STEP):
        out[start : start + ROW_STEP] = decode({k: t[start : start + ROW_STEP] for k, t in flat.items()}).to(BF)
    return out.view(*lead, width)


SIGNED4 = [float(v) for v in (*range(8), *range(-8, 0))]  # 4 bit 补码
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 = E2M1 + [-v for v in E2M1]


# --------------------------------------------------------------------------- 各种格式


def _qtip_book(codebook: torch.Tensor) -> torch.Tensor:
    """65536 项的表：下标 = 当前字节 + 前一字节 × 256，内容 = 4 个 bf16 权重（合成一个 int64）。"""
    codebook = codebook.float()
    key = torch.arange(65536, device=codebook.device)
    before_low, before_high = (key >> 8) & 3, key >> 12
    low, high = key & 15, (key >> 4) & 15
    first = (before_low << 8) | (before_high << 4) | low
    second = ((before_high & 3) << 8) | (low << 4) | high
    return torch.cat([codebook[first], codebook[second]], 1).to(BF).contiguous().view(torch.int64).flatten()



def qtip_codebook(table: torch.Tensor) -> torch.Tensor:
    """从 :func:`_qtip_book` 的大表取回原来的码表 [1024, 2]，下标是 10 bit 窗口。"""
    window = torch.arange(1024, device=table.device)
    return table[(window & 15) | (window >> 8) << 8 | ((window >> 4) & 15) << 12].view(BF).view(1024, 4)[:, :2].float()

def _qtip(p, table, info):
    """每 4 bit 决定 2 个权重，取值还取决于前面 6 bit（10 bit 滑动窗口查 1024 项码表）。"""
    packed = p["weight"]
    index = torch.zeros(*packed.shape, 4, dtype=torch.uint8, device=packed.device)
    index[..., 0] = packed
    index[..., 1:, 1] = packed[..., :-1]  # 每行第一个字节前面没有数据，窗口从 0 开始
    values = table.index_select(0, index.view(torch.int32).flatten()).view(BF)
    scale = p["weight_s_rel"].float() * p["weight_s_channel"].float()[..., None]
    return _scaled(values.view(*packed.shape[:-1], -1), scale)


def _grouped(bits: int):
    """w3a8 / w4a8 / w5a8 / w6a8：编号查表，乘组缩放后落到 int8 网格，再乘行缩放。

    低位部分在前、高位部分整段接在后面：3 = 2+1，5 = 4+1，6 = 4+2 bit。偶数列在低位。
    """
    planes = {3: (2, 1), 4: (4,), 5: (4, 1), 6: (4, 2)}[bits]

    def decode(p, book, info):
        width = p["weight"].shape[-1] * 8 // bits
        device = p["weight"].device
        if bits in (5, 6):  # 均匀刻度，编号从 1 开始
            top = 15 if bits == 5 else 31
            book = torch.arange(-1, 2**bits - 1, device=device, dtype=torch.float32) - top
        elif book is None:
            if bits == 3:
                raise ValueError("W3A8 权重缺少码表")
            book = torch.arange(-8, 8, device=device, dtype=torch.float32)
        book = book.float()

        def part(q):
            raw, at, shift, codes = _bytes(q["weight"]).to(torch.int32), 0, 0, 0
            for plane in planes:
                piece = raw[:, at : at + width * plane // 8]
                steps = torch.arange(0, 8, plane, device=device, dtype=torch.int32)
                codes = codes + ((piece[..., None] >> steps & (1 << plane) - 1).flatten(1) << shift)
                at, shift = at + piece.shape[1], shift + plane
            scale = q["weight_s_rel"].float()
            values = book.index_select(0, codes.flatten()).view(*scale.shape, -1)
            values = values.mul_(scale[..., None]).round_().clamp_(-127, 127).flatten(1)
            return values.mul_(q["weight_s_channel"].float())

        return _by_rows({**p, "weight_s_channel": p["weight_s_channel"][..., None]}, width, part)

    return decode


def _int8(p, book, info):
    """每行一个缩放的 int8。"""
    weight = p["weight"]
    if "weight_scale" not in p:  # 整个矩阵共用一个缩放
        return _by_rows(p, weight.shape[-1], lambda q: q["weight"].float().mul_(book.float()))
    scale = p["weight_scale"].reshape(*weight.shape[:-1], 1)
    return _by_rows({"weight": weight, "weight_scale": scale}, weight.shape[-1],
                    lambda q: q["weight"].float().mul_(q["weight_scale"].float()))


def _int4(p, book, info):
    """每行一个缩放的 4 bit 整数，偶数列在低 4 位。"""
    values = _lookup(p["weight"], _table("signed4", p["weight"].device, 2, SIGNED4))
    return _scaled(values, p["weight_scale"].reshape(*values.shape[:-1], 1).float())


def _untile(scale: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    """NVFP4 的缩放按 128 行 × 4 组一块交错存放（显卡的原生布局），这里还原成 [..., 行, 组]。"""
    if rows % 128 or groups % 4:
        raise ValueError(f"NVFP4 权重的尺寸不对：{rows} 行 {groups} 组")
    lead = scale.shape[: scale.dim() - (1 if scale.shape[-1] == rows * groups else 2)]
    blocks = _bytes(scale).reshape(-1, rows // 128, groups // 4, 32, 4, 4).permute(0, 1, 4, 3, 2, 5)
    return blocks.reshape(*lead, rows, groups).view(torch.float8_e4m3fn)


def _nvfp4(p, book, info):
    """4 bit 浮点（0/0.5/1/1.5/2/3/4/6），每 16 列一个 fp8 缩放，再乘整个矩阵的缩放。偶数列在高 4 位。"""
    packed = p["weight"]
    values = _lookup(packed, _table("e2m1", packed.device, 2, E2M1, high_first=True))
    scale = _untile(p["weight_scale"], packed.shape[-2], packed.shape[-1] // 8).float()
    overall = p["weight_scale_2"][:, None, None] if "weight_scale_2" in p else book
    return _scaled(values, scale * overall.float())


def _rba(p, book, info):
    """RBA 版 NVFP4：偶数列在低 4 位，整体缩放固定为 1/1024。"""
    packed = p["qweight"]
    values = _lookup(packed, _table("e2m1-low", packed.device, 2, E2M1))
    return _scaled(values, _untile(p["scales_swizzled"], packed.shape[-2], packed.shape[-1] // 8).float() / 1024)


# LatentFlow 渐进式没有公开数值表；下面是标准正态分布的最优量化刻度，已用官方 bf16 权重核对过：
# 行缩放正好等于该行的均方根，2bit 加上残差后误差从 39% 降到 16%。
LLOYD4 = [-1.5104, -0.4528, 0.4528, 1.5104]
LLOYD3 = [-1.2240, 0.0, 1.2240]


def _lf_plane(p, plane: str) -> torch.Tensor:
    codes, scale = p[f"codes_{plane}"], p[f"s_rel_{plane}"].float() * p[f"s_channel_{plane}"].float()[..., None]
    if plane == "ternary":  # 一个字节 5 个三进制数，每行末尾有补齐
        values = _lookup(codes, _table("lloyd3", codes.device, 5, LLOYD3))[..., : scale.shape[-1] * 64].contiguous()
    else:
        values = _lookup(codes, _table("lloyd4", codes.device, 4, LLOYD4))
    return _scaled(values, scale)


def _windows(codes: torch.Tensor, rows: int, columns: int, bits: int):
    """1/2/4bit 分级格式：编号沿“列”方向连续，每 16 行一块。依次给出 (哪些行, 12 bit 窗口)。"""
    each = 16 // bits
    words = codes.contiguous().view(torch.int16).reshape(-1, rows // 16, columns, bits)
    stream = words.permute(0, 1, 3, 2).reshape(-1, rows // each, columns).to(torch.int32) & 0xFFFF
    joined = stream.clone()
    before = stream[:, :-1] & 0xFFF
    before[:, 512 // each - 1 :: 512 // each] = 0  # 每 512 行重新开始
    joined[:, 1:] |= before << 16
    for i in range(each):
        yield slice(i, None, each), (joined >> 16 - bits * (i + 1)) & 0xFFF


def _tree(bits: int):
    def decode(p, book, info):
        rows, columns = p["scale"].shape[1], info["columns"]
        out = torch.empty(p["scale"].shape[0], rows, columns, dtype=BF, device=book.device)
        table = book.to(BF)
        for part, window in _windows(p["codes"], rows, columns, bits):
            out[:, part] = table.index_select(0, window.flatten()).view(window.shape)
        return out.mul_(p["scale"].to(BF)[..., None])

    return decode


def _tree4(p, book, info):
    """2bit 再加 2bit：两张 12 bit 窗口的表按行混合，落到 int8 网格。"""
    rows, columns = p["scale"].shape[1], info["columns"]
    out = torch.empty(p["scale"].shape[0], rows, columns, dtype=BF, device=book.device)
    first, second = book[0].to(torch.int32) * 128 + 4096, book[1].to(torch.int32)
    pairs = zip(_windows(p["codes"], rows, columns, 2), _windows(p["codes_more"], rows, columns, 2))
    for (part, a), (_, b) in pairs:
        value = second.index_select(0, b.flatten()).view(b.shape).mul_(p["mix"][:, part, None].to(torch.int32))
        value += first.index_select(0, a.flatten()).view(a.shape)
        out[:, part] = (value >> 13).clamp_(-127, 127).to(BF)
    return out.mul_(p["scale"].to(BF)[..., None])


def _group64(p, book, info):
    """RedRoman INT4：[专家, 列组, 行, 32 字节]，每 64 列一个 bf16 缩放；可带平滑系数和低秩修正。"""
    values = _lookup(p["q"], _table("signed4", p["q"].device, 2, SIGNED4))
    out = _scaled(values.view(*p["scale"].shape, -1), p["scale"][..., None])
    out = out.view(values.shape).transpose(1, 2).flatten(2)
    if "inv" in p:
        out = out * p["inv"][:, None]
    if "left" in p:
        out = (out.float() + p["left"].float() @ p["right"].float()).to(BF)
    return out


@dataclass(frozen=True)
class Format:
    label: str
    decode: Callable
    rotated: bool = False
    book: Callable = staticmethod(lambda t: t)  # 码表整理，每层只做一次


FORMATS = {
    "bf16": Format("BF16 原版", lambda p, book, info: p["weight"]),
    "qtip_tcq_2bit": Format("QTIP 2bit", _qtip, True, _qtip_book),
    "w3a8_int8": Format("W3A8", _grouped(3), True),
    "asym_w4a8_int8": Format("W4A8", _grouped(4), True),
    "w5a8_int8": Format("W5A8", _grouped(5), True),
    "w6a8_int8": Format("W6A8", _grouped(6), True),
    "int8_tensorwise": Format("INT8", _int8, True),
    "convrot_w4a4": Format("INT4 ConvRot", _int4, True),
    "nvfp4": Format("NVFP4", _nvfp4),
    "rba_nvfp4": Format("NVFP4（RBA）", _rba),
    "lf_ternary": Format("LatentFlow 三值", lambda p, book, info: _lf_plane(p, "ternary"), True),
    "lf_2bit": Format("LatentFlow 2bit", lambda p, book, info: _lf_plane(p, "2bit"), True),
    "lf_4bit": Format("LatentFlow 2+2bit", lambda p, book, info: _lf_plane(p, "2bit").add_(_lf_plane(p, "res2bit")), True),
    "tree_1bit": Format("分级 1bit", _tree(1), True),
    "tree_2bit": Format("分级 2bit", _tree(2), True),
    "tree_4bit": Format("分级 2+2bit", _tree4, True),
    "group64_int4": Format("INT4 G64（RedRoman）", _group64),
}


@dataclass
class Weight:
    """一个线性层的权重（可能是压缩的）。``rows`` / ``pick`` 只取一部分，不复制整块。"""

    parts: dict  # 名字 -> 张量，第 0 维都是行（专家权重则是专家编号）
    kind: str = "bf16"
    book: torch.Tensor | None = None
    info: dict = field(default_factory=dict)
    lora: tuple = ()  # 要加在输出上的 LoRA（lora.Adapter）；decode 出来的矩阵不含它

    @property
    def length(self) -> int:
        return next(iter(self.parts.values())).shape[0]

    @property
    def rotated(self) -> bool:
        return self.info.get("rotated", FORMATS[self.kind].rotated)

    def _map(self, f) -> "Weight":
        return Weight({k: f(t) for k, t in self.parts.items()}, self.kind, self.book, self.info)

    def rows(self, start: int, stop: int) -> "Weight":
        return self._map(lambda t: t[start:stop])

    def pick(self, index: torch.Tensor) -> "Weight":
        return self._map(lambda t: t.index_select(0, index))

    def decode(self, dtype=BF) -> torch.Tensor:
        return FORMATS[self.kind].decode(self.parts, self.book, self.info).to(dtype)


def make_weight(data: torch.Tensor) -> Weight:
    """没有压缩的权重。"""
    return Weight({"weight": data})

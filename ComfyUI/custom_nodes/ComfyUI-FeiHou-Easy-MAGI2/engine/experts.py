"""专家计算的快速路径：INT8 张量核心，RTX 30 系或更新的 NVIDIA 显卡。别的显卡用 model.py 里的通用算法。

输入和中间结果都在旋转过的基底里量化成 int8（每行一个缩放），误差约 1%，远小于权重本身的量化误差。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import codec, cuda

D, HIDDEN, TILE = 512, 2048, 128
QTIP = "qtip_tcq_2bit"
_programs: dict = {}


def program(device) -> cuda.Program | None:
    """这张卡的显卡程序；用不了时返回 None（只提示一次）。"""
    device = torch.device(device)
    if device.type != "cuda" or not torch.version.cuda:
        return None
    key = torch.cuda.current_device() if device.index is None else device.index
    if key not in _programs:
        made = None
        if torch.cuda.get_device_properties(key).major >= 8:
            try:
                made = cuda.Program(Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"), f"cuda:{key}")
            except Exception as error:
                print(f"[Easy MAGI-2] 快速专家计算用不了，改用通用算法（会慢一些）：{error}", flush=True)
        _programs[key] = made
    return _programs[key]


def suits(gate_up: codec.Weight, down: codec.Weight, d: int) -> bool:
    """旋转过的格式才适合 int8；没旋转的（NVFP4、BF16 等）有离群值，仍用通用算法。"""
    for weight in (gate_up, down):
        if weight.kind == QTIP and weight.parts["weight_s_rel"].dtype != torch.float8_e4m3fn:
            return False  # 显卡程序只认这一种组缩放
    return gate_up.rotated and down.rotated and d == D


class _Unpacker:
    """一个头组的某一层专家矩阵 -> int8 + 每行一个缩放。"""

    def __init__(self, program: cuda.Program, weight: codec.Weight):
        self.program, self.weight, self.qtip = program, weight, weight.kind == QTIP
        if self.qtip:
            book = codec.qtip_codebook(weight.book)
            self.top = book.abs().amax()
            self.book = (book * (127 / self.top)).contiguous()

    def __call__(self, first: int, last: int) -> tuple[torch.Tensor, torch.Tensor]:
        weight = self.weight.rows(first, last)
        if self.qtip:
            codes, relative, channel = (weight.parts[k].contiguous() for k in ("weight", "weight_s_rel", "weight_s_channel"))
            channel = channel.float()  # 有的模型文件存成 fp16，显卡程序按 fp32 读
            count, lines, width = *codes.shape[:2], codes.shape[2] * 4
        else:
            values = weight.decode().contiguous()
            count, lines, width = values.shape
        rows, size, device = count * lines, width // 4, next(iter(weight.parts.values())).device
        out = torch.empty(count, lines, width, dtype=torch.int8, device=device)
        scale = torch.empty(count, lines, device=device)
        if not self.qtip:
            self.program.run("pack_rows", (rows, 1), 128, values, width, out, scale)
            return out, scale
        self.program.run("unpack_qtip", (-(-rows // 16) * (size // 128), 1), 128, codes, relative, channel, self.book, self.top, rows, size, out, scale)
        return out, scale


def _plan(counts: np.ndarray, experts: int, lines: int):
    """每批 (首个专家, 末个专家, 这批的小块)；小块 = (批内专家, 起始行, 行数, 批内位置)。"""
    starts, batches = np.cumsum(counts) - counts, []
    first, used, tiles = 0, 0, []
    for e, count in enumerate(counts.tolist()):
        if tiles and (e - first >= experts or used + count > lines):
            batches.append((first, e, tiles))
            tiles, used = [], 0
        if not tiles:
            first = e
        for at in range(0, count, TILE):
            if tiles and used >= lines:  # 特别热门的专家分几批算
                batches.append((first, e + 1, tiles))
                first, tiles, used = e, [], 0
            size = min(TILE, count - at)
            tiles.append((e - first, int(starts[e]) + at, size, used))
            used += size
    if tiles:
        batches.append((first, len(counts), tiles))
    return batches


@dataclass
class Job:
    """一组头的任务表：配对按专家归拢后的顺序、分好的批次。"""

    pairs: torch.Tensor
    tiles: torch.Tensor
    batches: list


def prepare(ids: torch.Tensor, experts: int, batch: tuple[int, int]) -> Job:
    """ids [S, g, top_k]。``batch``：一批最多几个专家、多少行。

    要在开始传专家之前做好：任务表虽小，也得在同一条传输通道里排队，排在专家后面就要白等。
    """
    g, device = ids.shape[1], ids.device
    flat = (ids + torch.arange(g, device=device)[None, :, None] * experts).flatten()
    pairs = torch.argsort(flat, stable=True).int()
    batches = _plan(torch.bincount(flat, minlength=g * experts).cpu().numpy(), *batch)
    return Job(pairs, torch.tensor([t for *_, part in batches for t in part], dtype=torch.int32).to(device), batches)


def run(program: cuda.Program, job: Job, x: torch.Tensor, probs: torch.Tensor, weights) -> torch.Tensor:
    """x [S, g, 512]、probs [S, g, top_k] -> [S, g, 512]。"""
    S, g, top_k = probs.shape
    device, pairs, tiles, batches = x.device, job.pairs, job.tiles, job.batches
    inputs = x.reshape(S * g, D).contiguous().bfloat16()
    qx, sx = torch.empty(S * g, D, dtype=torch.int8, device=device), torch.empty(S * g, device=device)
    program.run("rotate_input", (S * g, 1), D // 16, inputs, qx, sx)
    lines = max(sum(t[2] for t in part) for *_, part in batches)
    hidden = torch.empty(lines, HIDDEN, dtype=torch.float16, device=device)
    qh, sh = torch.empty(lines, HIDDEN, dtype=torch.int8, device=device), torch.empty(lines, device=device)
    results = torch.empty(S * g * top_k, D, dtype=torch.bfloat16, device=device)
    unpack_in, unpack_out = (_Unpacker(program, w) for w in weights)
    at = 0
    for first, last, part in batches:
        mine = tiles[at:]
        at += len(part)
        w_in, s_in = unpack_in(first, last)
        w_out, s_out = unpack_out(first, last)
        program.run("gate_up", (HIDDEN // 64, len(part)), 256, mine, pairs, top_k, qx, sx, w_in, s_in, hidden)
        program.run("rotate_hidden", (sum(t[2] for t in part), 1), HIDDEN // 16, hidden, qh, sh)
        program.run("down", (D // TILE, len(part)), 256, mine, pairs, qh, sh, w_out, s_out, results)
    out = torch.empty(S * g, D, dtype=x.dtype, device=device)
    results, probs = results.view(S * g, top_k, D), probs.reshape(S * g, 1, top_k)
    for begin in range(0, S * g, 16384):
        rows = slice(begin, begin + 16384)
        out[rows] = torch.bmm(probs[rows], results[rows].float())[:, 0].to(x.dtype)
    return out.view(S, g, D)

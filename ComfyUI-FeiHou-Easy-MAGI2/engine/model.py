"""MAGI-2 的一次前向计算（单卡，逐层从 Store 取权重）。

结构：40 层，每层 = 注意力 + 前馈，外面各套一层四路残差混合（mHC）。
第 0、1、38、39 层的权重按 视频/音频/文字 各一套；中间 36 层的前馈是 16 头 × 256 专家的 MoE。
层内的行按模态排好序，所以“每种模态一套权重”就是对连续的一段行用一个矩阵。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import codec, experts
from .store import Layer, Store

VIDEO, AUDIO, TEXT = 0, 1, 2
ROWS = 4096  # 逐行运算（归一化、残差混合、门控）每次处理的行数，只影响显存峰值


@dataclass(frozen=True)
class Shape:
    """与官方结构一致；测试用缩小版时才改。"""

    hidden: int = 6144
    head_dim: int = 128
    heads_q: int = 64
    heads_kv: int = 8
    streams: int = 4
    moe_heads: int = 16
    experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    video_channels: int = 48
    audio_channels: int = 64
    time_channels: int = 64

    @property
    def rope_dim(self) -> int:
        """每个头里带位置信息的维数：6144 // 64 = 96，比 head_dim（128）小，剩下的 32 维不旋转。"""
        return self.hidden // self.heads_q


@dataclass(frozen=True)
class Budget:
    """一次放进显卡多少东西。影响速度和显存；对结果只有舍入级别的差别。"""

    head_group: int = 4  # 一次上传几个头的专家
    expert_batch: int = 64  # 一次展开几个专家
    row_batch: int = 32768  # 一次计算多少行（token × 选中的专家）


def _chunks(sizes: list[int], step: int = ROWS):
    """(行区间, 模态)，每段不跨模态。"""
    start = 0
    for modality, size in enumerate(sizes):
        for begin in range(start, start + size, step):
            yield slice(begin, min(begin + step, start + size)), modality
        start += size


def _rms(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * _rms_scale(x)


def _rms_scale(x: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(torch.linalg.vector_norm(x, dim=-1, keepdim=True).square_().div_(x.shape[-1]).add_(1e-6))


def _norm_(x: torch.Tensor, weight: torch.Tensor, sizes) -> torch.Tensor:
    """归一化，直接写回 ``x``：长视频时这一份有好几百 MB，不另存。"""
    weight = weight.view(-1, x.shape[-1])
    for rows, modality in _chunks(sizes):
        x[rows] = (_rms(x[rows]) * weight[modality if weight.shape[0] > 1 else 0]).to(x.dtype)
    return x


STEEP = 1.702


def _gated(pair: torch.Tensor) -> torch.Tensor:
    """截断的 SwiGLU：g = min(gate, 7)、u = clamp(up, ±7)，结果是 g·sigmoid(1.702·g)·(u+1) 的 1.702 倍。

    ``pair`` 是已经乘过 1.702 的 [gate | up]，会被改写。两个 1.702 都并进前后的矩阵乘里，
    这里只剩三遍读写，长视频时激活函数才不会比矩阵乘还慢。
    """
    gate, up = pair.chunk(2, -1)
    left = F.silu(gate.clamp_(max=7 * STEEP), inplace=True)  # = 1.702·g·sigmoid(1.702·g)
    return torch.addcmul(left, left, up.clamp_(-7 * STEEP, 7 * STEEP), value=1 / STEEP)


def _bmm(x: torch.Tensor, matrix: torch.Tensor, scale: float) -> torch.Tensor:
    """scale · x @ matrixᵀ，缩放在 fp32 的累加器里做，不多一次舍入。"""
    return torch.baddbmm(x.new_zeros(()), x, matrix.transpose(1, 2), beta=0, alpha=scale)


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    return _gated(x.mul_(STEEP)).mul_(1 / STEEP)


def _section(weight: codec.Weight, modality: int | None, out_features: int):
    """展开一种模态的矩阵（None：各模态共用），返回对若干行做线性变换的函数。"""
    matrix = (weight if modality is None else weight.rows(modality * out_features, (modality + 1) * out_features)).decode()

    def run(x: torch.Tensor) -> torch.Tensor:
        made = x.to(matrix.dtype)
        made = F.linear(codec.rotate(made) if weight.rotated else made, matrix)
        for adapter in weight.lora:
            made = made + adapter.delta(x, modality or 0, out_features).to(made.dtype)
        return made

    return run


def _chain(x: torch.Tensor, steps, sizes, out: torch.Tensor | None = None, add: bool = False) -> torch.Tensor:
    """依次经过几个线性层 ``steps`` = [(权重, 输出宽度), …]，中间用 SwiGLU 相连。

    按行分批一口气算到底，很宽的中间结果只占一批的显存。``out`` 可以就是 ``x``。
    """
    grouped, start = steps[0][0].length > steps[0][1], 0
    for modality, size in enumerate(sizes if grouped else [x.shape[0]]):
        if not size:
            continue
        runs = [_section(weight, modality if grouped else None, width) for weight, width in steps]
        for begin in range(start, start + size, ROWS):
            rows = slice(begin, min(begin + ROWS, start + size))
            part = runs[0](x[rows])
            for run in runs[1:]:
                part = run(_swiglu(part))
            if out is None:
                out = torch.empty(x.shape[0], part.shape[-1], dtype=part.dtype, device=x.device)
            out[rows] = out[rows] + part if add else part
        start += size
        del runs
    return out


def _linear(x: torch.Tensor, weight: codec.Weight, sizes, out_features: int) -> torch.Tensor:
    return _chain(x, [(weight, out_features)], sizes)


# --------------------------------------------------------------------------- 注意力


def _rotate_positions(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    half = rope.shape[-1] // 2
    sin, cos = rope[:, None, :half], rope[:, None, half:]
    a, b = x[..., :half], x[..., half : 2 * half]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., 2 * half :]], -1)


def _plain_attention(q, k, v, heads, scale, options):
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


def _biased_attention(q, k, v, sinks, attend, options) -> torch.Tensor:
    """汇点做成一个全 0 的键，打分由掩码直接加上：头的宽度仍是 128，正好是 INT8 内核最快的尺寸。"""
    S, H, D = q.shape
    share = H // k.shape[1]
    bias = q.new_zeros(H, 1, S + 1, dtype=torch.float32)
    bias[:, 0, S] = sinks.float()
    for g in range(k.shape[1]):
        heads = slice(g * share, (g + 1) * share)
        key, value = (F.pad(t[:, g], (0, 0, 0, 1))[None, None] for t in (k, v))
        got = attend(q[:, heads].transpose(0, 1)[None].contiguous(), key, value, share, D**-0.5, options, bias[None, heads].expand(1, share, S, S + 1))
        q[:, heads] = got[0].transpose(0, 1)
    return q


def _with_sinks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, attend=_plain_attention, options=None) -> torch.Tensor:
    """带“汇点”的注意力：每个头多一个键，打分恒为 sinks、数值为 0，只分走一部分权重。结果写在 ``q`` 里返回。

    ``attend.takes_bias(options)`` 为真时走 :func:`_biased_attention`；否则用任何注意力都能算的写法：
    给 q、k 各加 8 维：q 的附加维全为 1，普通键的附加维为 0，汇点键只有附加维有值，
    并把 sinks 拆成几个 bf16 的和以保住精度。这样一次标准的注意力就算完了。
    """
    if getattr(attend, "takes_bias", lambda options: False)(options):
        return _biased_attention(q, k, v, sinks, attend, options)
    S, H, D = q.shape
    G = k.shape[1]
    share = H // G
    extra = 8
    left, parts = sinks.double() * math.sqrt(D), []
    for _ in range(4):
        parts.append(left.to(torch.bfloat16))
        left = left - parts[-1].double()
    tail = torch.stack(parts + [torch.zeros_like(parts[0])] * (extra - len(parts)), -1)  # [H, extra]
    ones = q.new_ones(S, share, extra)
    for g in range(G):  # 每组 kv 单独算，显存峰值小
        heads = slice(g * share, (g + 1) * share)
        query = torch.cat([q[:, heads], ones], -1).transpose(0, 1)[None]
        key = q.new_zeros(share, S + 1, D + extra)
        key[:, :S, :D] = k[:, g]
        key[:, S, D:] = tail[heads]
        value = v.new_zeros(share, S + 1, D + extra)
        value[:, :S, :D] = v[:, g]
        got = attend(query, key[None], value[None], share, D**-0.5, options)
        q[:, heads] = got[0, ..., :D].transpose(0, 1)  # 这组头的 q 已经用完
    return q


def _attention(x: torch.Tensor, rope: torch.Tensor, sizes, w: dict, shape: Shape, attend=_plain_attention, options=None) -> torch.Tensor:
    H, G, D = shape.heads_q, shape.heads_kv, shape.head_dim
    x = _norm_(x, w["pre_norm"], sizes)
    gate = torch.empty(x.shape[0], H, device=x.device)
    table = w["gate"].view(-1, H, x.shape[-1])
    for rows, modality in _chunks(sizes):
        gate[rows] = torch.sigmoid(F.linear(x[rows].float(), table[modality if table.shape[0] > 1 else 0]))
    qkv = _linear(x, w["qkv"], sizes, (H + 2 * G) * D)
    q, k, v = qkv.view(-1, H + 2 * G, D).split([H, G, G], 1)

    def position_(t, weight):  # 就地
        weight = weight.view(-1, D)
        for rows, modality in _chunks(sizes):
            normed = _rms(t[rows]) * weight[modality if weight.shape[0] > 1 else 0]
            t[rows] = _rotate_positions(normed, rope[rows]).to(t.dtype)

    position_(q, w["q_norm"])
    position_(k, w["k_norm"])
    out = _with_sinks(q, k, v, w["sinks"], attend, options)
    del q, k, v, qkv
    for rows, _ in _chunks(sizes):
        out[rows] = (out[rows].float() * gate[rows][..., None]).to(torch.bfloat16)
    return _linear(out.flatten(1), w["proj"], sizes, x.shape[-1])


class Attention(torch.nn.Module):
    """一层的注意力。单独成模块，加速节点可以整体替换 ``forward``。

    x [L, hidden]：按 视频、音频、文字 排好序的行（之后不再用，可以就地改写），``sizes`` 是各自的行数；rope [L, rope_dim]；
    ``weights``：这一层的 qkv、proj、gate、sinks、pre_norm、q_norm、k_norm。返回 [L, hidden]。
    """

    def __init__(self, shape: Shape, attend=_plain_attention):
        super().__init__()
        self.shape, self.attend = shape, attend

    def forward(self, x, rope, sizes, weights, transformer_options=None):
        return _attention(x, rope, sizes, weights, self.shape, self.attend, transformer_options)


class Block(torch.nn.Module):
    def __init__(self, shape: Shape, attend=_plain_attention):
        super().__init__()
        self.attn = Attention(shape, attend)


def make_blocks(layers: int, shape: Shape, attend=_plain_attention) -> torch.nn.ModuleList:
    return torch.nn.ModuleList(Block(shape, attend) for _ in range(layers))


# --------------------------------------------------------------------------- 专家


def _route(x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, shape: Shape):
    """x [S, H, d] -> 每个 token、每个头选中的专家编号和权重，都是 [S, H, top_k]。"""
    S, H, d = x.shape
    ids = torch.empty(S, H, shape.top_k, dtype=torch.long, device=x.device)
    probs = torch.empty(S, H, shape.top_k, device=x.device)
    router, bias = router.view(H, shape.experts, d).transpose(1, 2), bias.view(H, 1, shape.experts)
    for begin in range(0, S, ROWS):
        rows = slice(begin, begin + ROWS)
        scores = torch.sigmoid(torch.bmm(x[rows].float().transpose(0, 1), router))  # [H, s, E]
        chosen = (scores + bias).topk(shape.top_k, -1).indices  # 偏置只影响选谁，不影响权重
        picked = F.normalize(scores.gather(-1, chosen), p=1, dim=-1, eps=1e-12) * shape.route_scale
        ids[rows], probs[rows] = chosen.transpose(0, 1), picked.transpose(0, 1)
    return ids, probs


def _run_experts(x: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor, weights, shape: Shape, budget: Budget) -> torch.Tensor:
    """x [S, g, d]、ids/probs [S, g, top_k]，这 g 个头的专家已在显卡上（压缩形式）。

    把（token，专家）配对按专家归拢，行数相近的专家凑一批，补齐后一次批量矩阵乘；
    结果先放回各自的位置再加权求和，所以与分批方式无关，每次运行都一样。
    """
    S, g, d = x.shape
    gate_up, down = weights
    top_k, E = shape.top_k, shape.experts
    inputs = x.flatten(0, 1)
    if gate_up.rotated:
        inputs = codec.rotate(inputs)
    flat = (ids + torch.arange(g, device=x.device)[None, :, None] * E).flatten()
    pairs = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=g * E)
    starts = counts.cumsum(0) - counts
    ranked = torch.argsort(counts, descending=True, stable=True)
    sizes = counts[ranked].tolist()

    total = flat.numel()
    results = torch.empty(total + 1, d, dtype=x.dtype, device=x.device)  # 最后一行接收补齐用的空行
    done = 0
    while done < len(sizes) and sizes[done]:
        width = sizes[done]
        size = max(1, min(budget.expert_batch, budget.row_batch // width))
        while size > 1 and (done + size > len(sizes) or not sizes[done + size - 1]):
            size -= 1
        chosen = ranked[done : done + size]
        w_in, w_out = gate_up.pick(chosen).decode(x.dtype), down.pick(chosen).decode(x.dtype)
        begin, count = starts[chosen][:, None], counts[chosen][:, None]
        for at in range(0, width, budget.row_batch):
            place = torch.arange(at, min(at + budget.row_batch, width), device=x.device)[None]
            real = place < count
            pair = pairs[(begin + place).clamp_(max=total - 1)]
            rows = inputs.index_select(0, (pair // top_k).flatten()).view(*pair.shape, d)
            hidden = _gated(_bmm(rows, w_in, STEEP))
            if down.rotated:
                hidden = codec.rotate(hidden)
            made = _bmm(hidden, w_out, 1 / STEEP)
            results.index_copy_(0, torch.where(real, pair, total).flatten(), made.flatten(0, 1))
        done += size

    results, probs = results[:total].view(S * g, top_k, d), probs.reshape(S * g, top_k, 1)
    out = torch.empty(S * g, d, dtype=x.dtype, device=x.device)
    for begin in range(0, S * g, ROWS * 4):
        rows = slice(begin, begin + ROWS * 4)
        out[rows] = (results[rows].float() * probs[rows]).sum(1).to(x.dtype)
    return out.view(S, g, d)


def _groups(shape: Shape, budget: Budget) -> list[tuple[int, int]]:
    return [(h, min(h + budget.head_group, shape.moe_heads)) for h in range(0, shape.moe_heads, budget.head_group)]


def _fetch_experts(layer: Layer, store: Store, shape: Shape, group: tuple[int, int]):
    return store.fetch(lambda: layer.experts(group[0] * shape.experts, group[1] * shape.experts))


def _moe(x: torch.Tensor, following, layer: Layer, store: Store, w: dict, shape: Shape, budget: Budget) -> torch.Tensor:
    """每个头只读写自己的那几列，结果直接写回 ``x``。``following``：已经在传的第一组专家。"""
    H = shape.moe_heads
    heads = x.view(x.shape[0], H, -1)
    ids, probs = _route(heads, w["router"], w["bias"], shape)
    groups = _groups(shape, budget)
    fast = experts.program(x.device) if experts.suits(*following[0], heads.shape[-1]) else None
    batch = min(32, budget.expert_batch), budget.row_batch
    jobs = [] if fast is None else [experts.prepare(ids[:, a:b], shape.experts, batch) for a, b in groups]
    for n, (first, last) in enumerate(groups):
        weights = store.ready(following)
        following = _fetch_experts(layer, store, shape, groups[n + 1]) if n + 1 < len(groups) else None  # 边算边传下一组
        mine = heads[:, first:last]
        if fast is not None:
            mine.copy_(experts.run(fast, jobs[n], mine, probs[:, first:last], weights))
        else:
            mine.copy_(_run_experts(mine, ids[:, first:last], probs[:, first:last], weights, shape, budget))
        del weights
    return x


# --------------------------------------------------------------------------- 一层


def _mix_in(s: torch.Tensor, proj: torch.Tensor, bias: torch.Tensor, sizes):
    """四路残差 [S, n, c] -> (分支输入, 回写系数, 混合矩阵)。混合矩阵用 Sinkhorn 归一成双随机。"""
    S, n, c = s.shape
    proj = proj.view(-1, 2 * n + n * n, n * c)
    inp = torch.empty(S, c, dtype=s.dtype, device=s.device)
    post = torch.empty(S, n, dtype=s.dtype, device=s.device)
    raw = torch.empty(S, n, n, device=s.device)
    for rows, modality in _chunks(sizes):
        part = s[rows].float()
        flat = part.flatten(1)
        h = F.linear(flat, proj[modality if proj.shape[0] > 1 else 0]).mul_(_rms_scale(flat)) + bias
        a, b, m = h.split([n, n, n * n], -1)
        inp[rows] = torch.bmm(torch.sigmoid(a).to(s.dtype).float()[:, None], part)[:, 0].to(s.dtype)
        post[rows], raw[rows] = (2 * torch.sigmoid(b)).to(s.dtype), m.view(-1, n, n)
    m = torch.softmax(raw, -1) + 1e-12
    for _ in range(20):  # 矩阵很小，所有行一起算，不必每 4096 行重来一遍
        m = m / (m.sum(-2, keepdim=True) + 1e-12)
        m = m / (m.sum(-1, keepdim=True) + 1e-12)
    return inp, post, m.to(s.dtype)


def _mix_out(s: torch.Tensor, out: torch.Tensor, post: torch.Tensor, mix: torch.Tensor) -> None:
    """把分支输出写回四路残差（原地）。"""
    for begin in range(0, s.shape[0], ROWS):
        rows = slice(begin, begin + ROWS)
        # 混合与回写并成一次矩阵乘：累加在 fp32 里做，只在写回时舍入一次
        s[rows] = torch.bmm(torch.cat([mix[rows], post[rows][..., None]], -1), torch.cat([s[rows], out[rows][:, None]], 1))


def _dense_weights(layer: Layer) -> tuple[dict, dict, dict]:
    attention = {
        "pre_norm": layer.get("attention.pre_norm.weight"), "gate": layer.get("attention.linear_g.weight"),
        "qkv": layer.weight("attention.linear_qkv"), "proj": layer.weight("attention.linear_proj"),
        "q_norm": layer.get("attention.q_norm.weight"), "k_norm": layer.get("attention.k_norm.weight"),
        "sinks": layer.get("attention.sinks"),
    }
    mixing = {k: layer.get(k) for k in ("mhc_attn.proj.weight", "mhc_attn.bias", "mhc_mlp.proj.weight", "mhc_mlp.bias")}
    mlp = {"pre_norm": layer.get("mlp.pre_norm.weight")}
    if layer.has("mlp.moe_mlp.router.weight"):
        mlp |= {"router": layer.get("mlp.moe_mlp.router.weight"), "bias": layer.get("mlp.moe_mlp.router.expert_bias")}
        mlp |= {n: layer.weight(f"mlp.{n}") for n in (
            "split_linear", "merge_linear", "shared_gate_up_proj", "shared_down_proj",
            "modality_gate_up_proj", "modality_down_proj")}
    else:
        mlp |= {n: layer.weight(f"mlp.{n}") for n in ("gate_up_proj", "down_proj")}
    return attention, mixing, mlp


def _feed_forward(x: torch.Tensor, layer: Layer, store: Store, w: dict, sizes, shape: Shape, budget: Budget) -> torch.Tensor:
    hidden = x.shape[-1]
    groups = w["pre_norm"].numel() // hidden
    x = _norm_(x, w["pre_norm"], sizes)

    def steps(prefix: str, count: int):
        up, down = w[f"{prefix}gate_up_proj"], w[f"{prefix}down_proj"]
        return [(up, up.length // count), (down, hidden)]

    if "router" not in w:
        return _chain(x, steps("", groups), sizes, out=x)

    split = w["split_linear"]
    following = _fetch_experts(layer, store, shape, _groups(shape, budget)[0])  # 边算下面的线性层边传
    routed = _moe(_linear(x, split, sizes, split.length), following, layer, store, w, shape, budget)
    routed = _linear(routed, w["merge_linear"], sizes, hidden)
    extra = _chain(x, steps("shared_", 1), sizes)
    return routed.add_(_chain(x, steps("modality_", 3), sizes, out=extra, add=True))


# --------------------------------------------------------------------------- 整个模型


def rope_features(coords: torch.Tensor, dim: int) -> torch.Tensor:
    """坐标 [L, 10]（文字序号；t h w；网格 T H W；参考 T H W）-> [sin | cos]。"""
    n = dim // 8
    bands = 1.0 / (10000.0 ** (torch.arange(n, device=coords.device, dtype=torch.float32) / n))
    thw, size, reference = coords[:, 1:4], coords[:, 4:7], coords[:, 7:10]
    scale = torch.where((size == 1) & (reference == 1), 1.0, (reference - 1) / (size - 1))
    centre = (size - 1) / 2
    centre[:, 0] = 0
    position = torch.cat([coords[:, :1], (thw - centre) * scale], -1)
    angle = position[..., None] * bands
    return torch.cat([angle.sin(), angle.cos()], 1).flatten(1)


class Transformer:
    def __init__(self, store: Store, shape: Shape = Shape(), budget: Budget = Budget(), blocks=None, options: dict | None = None):
        self.store, self.shape, self.budget = store, shape, budget
        self.blocks = make_blocks(len(store.tiers), shape) if blocks is None else blocks
        self.options = options or {}

    @torch.no_grad()
    def forward(self, x, text, coords, modality, time_features, tick=lambda layer: None) -> torch.Tensor:
        """x [L, 64] 视频/音频行，text [n, 5120] 文字行（按行序），返回 [L, 64] 的速度（fp32）。"""
        shape, shared = self.shape, self.store.shared
        order = torch.argsort(modality, stable=True)
        sizes = torch.bincount(modality, minlength=3).tolist()
        rope = rope_features(coords, shape.rope_dim)[order]

        # 三种模态各用自己的线性层映射到 4 路残差；前 64 个通道写扩散时间
        L, width = x.shape[0], shape.hidden * shape.streams
        state = torch.empty(L, width, dtype=torch.bfloat16, device=x.device)
        x, times = x[order], time_features[order]
        text_start = L - sizes[TEXT]
        for rows, m in _chunks(sizes):
            name = ("video", "audio", "text")[m]
            weight, bias = shared[f"pre_adapter.{name}_embedder.weight"], shared[f"pre_adapter.{name}_embedder.bias"]
            source = text[rows.start - text_start : rows.stop - text_start] if m == TEXT else x[rows, : weight.shape[1]]
            state[rows] = F.linear(source.float(), weight.float(), bias.float()).to(state.dtype)
        state[:, : times.shape[1]] = times.to(state.dtype)

        streams = state.view(L, shape.streams, shape.hidden)
        for i in range(len(self.store.tiers)):
            tick(i)
            with self.store.layer(i) as layer:
                attention, mixing, mlp = self.store.ready(self.store.fetch(lambda: _dense_weights(layer)))
                inp, post, mix = _mix_in(streams, mixing["mhc_attn.proj.weight"], mixing["mhc_attn.bias"], sizes)
                out = self.blocks[i].attn(inp, rope, sizes, attention, {**self.options, "block_index": i})
                _mix_out(streams, out, post, mix)
                del attention, out
                inp, post, mix = _mix_in(streams, mixing["mhc_mlp.proj.weight"], mixing["mhc_mlp.bias"], sizes)
                out = _feed_forward(inp, layer, self.store, mlp, sizes, shape, self.budget)
                _mix_out(streams, out, post, mix)
                del mixing, mlp, out, inp, post, mix

        result = torch.zeros(L, max(shape.video_channels, shape.audio_channels), device=x.device)
        for rows, m in _chunks(sizes):
            if m != TEXT:
                weight = shared[f"post_adapter.final_linear_{('video', 'audio')[m]}.weight"].float()
                result[rows, : weight.shape[0]] = F.linear(_rms(state[rows]), weight)
        out = torch.empty_like(result)
        out[order] = result
        return out

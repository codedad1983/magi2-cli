"""One-device MAGI-2 with mmap-backed blocks and bounded batches of routed experts."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import magi2 as m
from .grouped import grouped_mm
from .magi2_config import load_config
from .weights import Matrix, Swap, inspect_checkpoint, rotate, staged_banks, unpack


def config():
    return load_config(str(Path(__file__).with_name("magi2.json")))


def chunks(sizes, step):
    """Contiguous token intervals with their modality and corresponding RMSNorm sizes."""
    start = 0
    for i, size in enumerate(sizes):
        for offset in range(0, size, step):
            n = min(size - offset, step)
            yield slice(start + offset, start + offset + n), i, [n if j == i else 0 for j in range(len(sizes))]
        start += size


class Projector(torch.nn.Module):
    def __init__(self, source, matrix):
        super().__init__()
        self.matrix = matrix
        self.out_features = source.out_features
        self.num_modality = source.num_modality

    def forward(self, x, sizes=None):
        d = self.out_features
        if self.num_modality == 1:
            return self.matrix.apply(x, 0, d)
        out = x.new_empty(len(x), d)
        for i, (src, dst) in enumerate(zip(x.split(sizes), out.split(sizes))):
            if len(src):
                dst.copy_(self.matrix.apply(src, i*d, (i+1)*d))
        return out


def _load(handle, module, prefix, device):
    """Install small tensors directly. Large projections retain just their file views."""
    for name, old in list(module.named_modules()):
        if not isinstance(old, m.GroupedLinear) or old.weight.dtype != torch.bfloat16:
            continue
        matrix = Matrix(handle, prefix + name + ".weight", old.weight.shape)
        parent, _, attr = name.rpartition(".")
        setattr(module.get_submodule(parent), attr, Projector(old, matrix))
    for name, param in list(module.named_parameters()) + list(module.named_buffers()):
        if name.endswith("rope.bands"):
            module.rope.bands = m._freq_bands(module.rope.head_dim // 8).to(device)
            continue
        parent, _, attr = name.rpartition(".")
        obj = module.get_submodule(parent)
        if attr in ("W_gate_up", "W_down"):
            setattr(obj, "source_" + attr, Matrix(handle, prefix + name, param.shape))
            delattr(obj, attr)
            continue
        v = handle.get_tensor(prefix + name)
        if v.dtype != param.dtype or v.shape != param.shape:
            raise ValueError(f"Unexpected tensor {prefix}{name}, got {v.dtype} {list(v.shape)}")
        v = v.to(device)
        if isinstance(param, torch.nn.Parameter):
            v = torch.nn.Parameter(v, requires_grad=False)
        setattr(obj, attr, v)
    return module.eval()


def _ffn(x, gate_up, down, sizes, options):
    """Reuse the active modality's two matrices across bounded token chunks."""
    result = torch.empty_like(x)
    g, p = gate_up.matrix, down.matrix
    for i, (rows, dst) in enumerate(zip(x.split(sizes), result.split(sizes))):
        if not len(rows):
            continue
        n, d = gate_up.out_features, down.out_features
        left = g.materialize(i*n, (i+1)*n, x.device)
        right = p.materialize(i*d, (i+1)*d, x.device)
        for a, b in zip(rows.split(options.token_chunk), dst.split(options.token_chunk)):
            h = m.swiglu7(F.linear(rotate(a) if g.rotated else a, left)).to(x.dtype)
            torch.mm(rotate(h) if p.rotated else h, right.T, out=b)
            del h
        del left, right
    return result


def _experts(moe, x, options, interrupt):
    """Route one head at a time, then load paired gate/up and down tiles in expert order."""
    rows, d, E, H = len(x), moe.d_head, moe.num_experts, moe.num_heads
    src = x.view(rows, H, d)
    gate, down = moe.source_W_gate_up, moe.source_W_down
    out = torch.empty_like(src)
    batch = options.experts_per_batch
    prefetch = options.prefetch and x.is_cuda
    routing = moe.router.weight.view(H, E, d)
    bias = moe.router.expert_bias.view(H, E)
    for h in range(H):
        interrupt()
        head = src[:, h]
        scores = torch.sigmoid(F.linear(head.float(), routing[h]))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        weights = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        flat = ids.flatten()
        order = flat.argsort(stable=True)
        counts = torch.bincount(flat, minlength=E).tolist()
        tokens, weights = order // moe.top_k, weights.flatten()[order]
        del scores, flat, ids, order
        if gate.rotated:
            head = rotate(head)
        acc = torch.zeros(rows, d, device=x.device, dtype=torch.float32)
        spans = [(h*E+i, h*E+min(E, i+batch)) for i in range(0, E, batch) if any(counts[i:i+batch])]
        begin = 0
        # A small queue of CUDA events prevents an unbounded backlog of pinned host reads.
        events = []
        for (lo, hi), (gs, ds) in zip(spans, staged_banks(gate, down, spans, prefetch)):
            lengths = counts[lo-h*E:hi-h*E]
            end = begin + sum(lengths)
            idx = tokens[begin:end]
            if len(events) >= 2:
                events.pop(0).synchronize()
            wg = unpack(gate.fmt, [t.to(x.device, non_blocking=prefetch) for t in gs])
            wd = unpack(down.fmt, [t.to(x.device, non_blocking=prefetch) for t in ds])
            if prefetch:
                events.append(torch.cuda.current_stream(x.device).record_event())
            # A very hot expert can receive every token. Bound the FP32 SwiGLU
            # temporaries independently from the number of loaded experts.
            limit = max(2048, options.token_chunk * 8)
            for offset in range(0, len(idx), limit):
                take = idx[offset:offset+limit]
                size = lengths
                if len(idx) > limit:
                    size, cursor = [], 0
                    for n in lengths:
                        size.append(max(0, min(cursor+n, offset+limit) - max(cursor, offset)))
                        cursor += n
                pair = grouped_mm(head.index_select(0, take), wg, size, fast=options.fast_grouped_mm)
                hidden = m.swiglu7(pair).to(x.dtype)
                del pair
                args = rotate(hidden) if down.rotated else hidden
                y = grouped_mm(args, wd, size, fast=options.fast_grouped_mm)
                scale = weights[begin+offset:begin+offset+len(take)]
                acc.index_add_(0, take, y.float().mul_(scale[:, None]))
                del hidden, args, y
            del wg, wd, gs, ds
            begin = end
        out[:, h].copy_(acc)
        del acc, head
    return out.flatten(1)


def _mlp(module, x, ctx, options, interrupt):
    x = module.pre_norm(x, ctx.sizes)
    if isinstance(module, m.MLP):
        return _ffn(x, module.gate_up_proj, module.down_proj, ctx.sizes, options)
    routed = module.merge_linear(_experts(module.moe_mlp, module.split_linear(x), options, interrupt))
    shared = _ffn(x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options)
    specific = _ffn(x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options)
    return routed.add_(shared.add_(specific))


def _attention(a, x, rope, ctx, options):
    """Bound FP32 Q/K normalization, rotary and gate work to a slice of the sequence."""
    H, G, D = a.num_heads_q, a.num_heads_kv, a.head_dim
    x = a.pre_norm(x, ctx.sizes)
    gates = a.linear_g(x.float(), ctx.sizes).sigmoid_()
    raw = a.linear_qkv(x, ctx.sizes)
    q = x.new_empty((len(x), H, D))
    k = x.new_empty((len(x), G, D))
    v = torch.empty_like(k)
    for sl, _, sizes in chunks(ctx.sizes, options.token_chunk):
        qr, kr, vr = raw[sl].split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        pos = ctx.perm[sl]
        coord = rope[pos]
        q[pos] = m.apply_rope(a.q_norm(qr.reshape(-1, H, D), sizes), coord)
        k[pos] = m.apply_rope(a.k_norm(kr.reshape(-1, G, D), sizes), coord)
        v[pos] = vr.reshape(-1, G, D)
    del qr, kr, vr, raw
    attended = m.attention_with_sinks(q, k, v, a.sinks, ctx.valid)
    del q, k, v
    result = torch.empty_like(attended)
    for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
        result[sl].copy_(attended[ctx.perm[sl]].float().mul_(gates[sl, :, None]))
    del attended
    return a.linear_proj(result.flatten(1), ctx.sizes)


@torch.inference_mode()
def run_layer(path, i, hidden, rope, ctx, cfg, options=Swap(), interrupt=lambda: None):
    """Update a contiguous, modality-sorted hidden state in place."""
    with safe_open(path, framework="pt", device="cpu") as f:
        with torch.device("meta"):
            layer = m.TransformerLayer(cfg, i)
        _load(f, layer, f"block.layers.{i}.", hidden.device)
        s = hidden.view(len(hidden), layer.n, -1)
        for is_attn, branch in ((True, layer.mhc_attn), (False, layer.mhc_mlp)):
            interrupt()
            x = hidden.new_empty((len(s), cfg.hidden_size))
            post = hidden.new_empty(len(s), layer.n)
            res = hidden.new_empty(len(s), layer.n, layer.n)
            for sl, _, sizes in chunks(ctx.sizes, options.token_chunk):
                post[sl], res[sl], x[sl] = branch.pre(s[sl], SimpleNamespace(sizes=sizes))
            out = (_attention(layer.attention, x, rope, ctx, options) if is_attn
                   else _mlp(layer.mlp, x, ctx, options, interrupt))
            del x
            for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                s[sl].copy_(branch.post(s[sl], out[sl], post[sl], res[sl]))
            del out, res, post
    return hidden


class StreamingTransformer:
    def __init__(self, root, options, device, on_layer, interrupt, cfg=None):
        self.cfg = cfg or config().arch_config
        self.files = inspect_checkpoint(root, self.cfg.num_layers)
        self.options, self.on_layer, self.interrupt = options, on_layer, interrupt
        with safe_open(self.files[0], framework="pt", device="cpu") as f:
            with torch.device("meta"):
                pre, post = m.PreAdapter(self.cfg), m.PostAdapter(self.cfg)
            self.pre = _load(f, pre, "pre_adapter.", device)
            self.post = _load(f, post, "post_adapter.", device)

    @torch.inference_mode()
    def __call__(self, x, text, coords, modality, time_features, valid):
        ctx = m.ForwardContext(modality, valid)
        rope = self.pre.rope(coords)
        size = self.options.token_chunk
        hidden = x.new_empty(len(x), self.pre.width, dtype=torch.bfloat16)
        p = 0
        for sl, kind, sizes in chunks(ctx.sizes, size):
            idx = ctx.perm[sl]
            n = sizes[m.TEXT]
            hidden[sl] = self.pre(x[idx], text[p:p+n], modality[idx])
            hidden[sl, :time_features.shape[1]] = time_features[idx]
            p += n
        for i, file in enumerate(self.files[1:]):
            run_layer(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt)
            self.on_layer()
        out = x.new_empty(len(x), self.post.out_dim)
        for sl, _, _ in chunks(ctx.sizes, size):
            idx = ctx.perm[sl]
            out[idx] = self.post(hidden[sl], modality[idx])
        return out

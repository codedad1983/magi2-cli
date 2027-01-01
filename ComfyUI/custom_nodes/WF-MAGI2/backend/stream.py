"""One-device MAGI-2 with mmap-backed blocks and bounded batches of routed experts."""
from __future__ import annotations

from pathlib import Path

import logging
import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import ada_fp8, magi2 as m, turing
from .sampling_cpu import sampler_cores
from .grouped import (
    can_use_int8_grouped_mm,
    can_use_triton_swiglu,
    fast_attn_gate_mul_inplace,
    fast_mhc_mix,
    fast_mhc_post,
    fast_rms_norm,
    grouped_mm,
    grouped_mm_int8,
    prepare_groups,
    swiglu7,
    swiglu7_rotate,
)
from .magi2_config import load_config
from .memory import residual_buffer
from .nvme_io import DIRECT_FORMATS
from .weights import (
    BankReader,
    HostCache,
    Matrix,
    PinnedStaging,
    ShardWarmer,
    Swap,
    _EVICT_RESERVE_BYTES,
    _GIB,
    _readahead_capacity,
    supports_readahead,
    readahead_workers,
    _cuda_headroom,
    inspect_checkpoint,
    rotate,
    uncached_file_ranges,
    unpack,
)

_HIGH_VRAM_INT8_HEADROOM = 10 * _GIB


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
        self.dmd2 = None
        self.out_features = source.out_features
        self.num_modality = source.num_modality

    def weight_for(self, kind, device):
        d = self.out_features
        i = kind if self.num_modality > 1 else 0
        w = ada_fp8.dense_weight(self.matrix, i*d, (i+1)*d, device)
        if w is not None:
            return w
        return self.matrix.materialize(i*d, (i+1)*d, device)

    def forward(self, x, step, *, rotated=False):
        # Split/merge projections have one weight across all modalities.
        weight = self.weight_for(0, x.device)
        out = x.new_empty(len(x), self.out_features)
        need_rotate = self.matrix.rotated and not rotated
        if not need_rotate and not isinstance(weight, ada_fp8.Dense):
            torch.mm(x, weight.T, out=out)
            return out
        for src, dst in zip(x.split(step), out.split(step)):
            ada_fp8.linear(rotate(src) if need_rotate else src, weight, dst)
        return out


def _load(handle, module, prefix, device, cache=None, *, source=None):
    """Install small tensors directly. Large projections retain just their file views."""
    for name, old in list(module.named_modules()):
        if not isinstance(old, m.GroupedLinear) or old.weight.dtype != torch.bfloat16:
            continue
        matrix = Matrix(handle, prefix + name + ".weight", old.weight.shape, cache)
        parent, _, attr = name.rpartition(".")
        setattr(module.get_submodule(parent), attr, Projector(old, matrix))
    for name, param in list(module.named_parameters()) + list(module.named_buffers()):
        if name.endswith("rope.bands"):
            module.rope.bands = m._freq_bands(module.rope.head_dim // 8).to(device)
            continue
        parent, _, attr = name.rpartition(".")
        obj = module.get_submodule(parent)
        if attr in ("W_gate_up", "W_down"):
            setattr(obj, "source_" + attr, Matrix(handle, prefix + name, param.shape, cache, source=source))
            delattr(obj, attr)
            continue
        v = handle.get_tensor(prefix + name)
        if v.dtype != param.dtype or v.shape != param.shape:
            raise ValueError(f"Unexpected tensor {prefix}{name}, got {v.dtype} {list(v.shape)}")
        # Only used while preparing a step. Keep the 480 MiB text projection
        # on its CPU mapping across the 40 transformer layers.
        if not (isinstance(module, m.PreAdapter) and parent == "text_embedder"):
            v = v.to(device)
        if isinstance(param, torch.nn.Parameter):
            v = torch.nn.Parameter(v, requires_grad=False)
        setattr(obj, attr, v)
    return module.eval()


def _ffn(x, gate_up, down, sizes, options, add_to=None, *, rotated=False):
    """Reuse the active modality's two matrices across bounded token chunks."""
    result = torch.empty_like(x) if add_to is None else add_to
    g, p = gate_up.matrix, down.matrix
    need_rotate = g.rotated and not rotated
    fuse_int8_rot = down.dmd2 is None and p.fmt == "int8_tensorwise" and p.rotated and options.fast_grouped_mm
    for i, (rows, dst) in enumerate(zip(x.split(sizes), result.split(sizes))):
        if not len(rows):
            continue
        left = gate_up.weight_for(i, x.device)
        right = down.weight_for(i, x.device)
        for a, b in zip(rows.split(options.token_chunk), dst.split(options.token_chunk)):
            pair = ada_fp8.linear(rotate(a) if need_rotate else a, left)
            if gate_up.dmd2 is not None:
                gate_up.dmd2.add_(pair, a, i)
            h = None
            if fuse_int8_rot:
                projected = swiglu7_rotate(pair, fast=True)
                del pair
            else:
                h = swiglu7(pair, fast=options.fast_grouped_mm)
                del pair
                projected = rotate(h) if p.rotated else h
                if down.dmd2 is None:
                    del h
            ada_fp8.linear(projected, right, b, add=add_to is not None)
            if down.dmd2 is not None:
                down.dmd2.add_(b, h, i)
                del h
            del projected
        del left, right
    return result


def _experts(moe, x, options, interrupt, staging=None, *, on_consumed=None, reuse_split=False):
    """Route experts and stream paired gate/up and down tiles.

    Preserves the bounded one-head-at-a-time path for non-INT8 formats and
    low-VRAM devices. Uses continuous cross-head pipelining for INT8 only when
    ample VRAM headroom is available.
    """
    rows, d, E, H = len(x), moe.d_head, moe.num_experts, moe.num_heads
    src = x.view(rows, H, d)
    gate, down = moe.source_W_gate_up, moe.source_W_down
    # The split projection is private scratch. The one-head path writes
    # each head only after its last gather, and subsequent heads are disjoint.
    out = src if reuse_split else torch.empty_like(src)
    prefetch = options.prefetch and x.is_cuda
    routing = moe.router.weight.view(H, E, d)
    bias = moe.router.expert_bias.view(H, E)
    high_vram_int8 = (
        gate.fmt == "int8_tensorwise" and down.fmt == "int8_tensorwise"
        and options.fast_grouped_mm and x.is_cuda
        and _cuda_headroom(x.device) >= max(_HIGH_VRAM_INT8_HEADROOM, rows * 96 * 1024 + 2 * _GIB)
    )
    with BankReader(gate, down, x.device, prefetch, staging=staging, on_consumed=on_consumed) as reader:
        if options.expert_stats is not None:
            reader.layer_index = moe._layer_index
            reader.layer_path = moe._layer_path
            reader.expert_stats = options.expert_stats
        if high_vram_int8:
            return _heads_int8_high_vram(moe, options, interrupt, reader, src, out, routing, bias)
        return _heads(moe, options, interrupt, reader, src, out, routing, bias)


def _slice_bank(fmt, parts, lo, hi):
    if lo == 0 and hi == parts[0].shape[0]:
        return parts
    return [t if (fmt == "asym_w4a8_int8" and i == 3) else t[lo:hi] for i, t in enumerate(parts)]


def _expert_chunks(lengths, limit):
    """Yield (e_lo, e_hi, offset, count, sub_lengths) groups bounded by limit rows.

    Keeps whole experts intact whenever an expert fits within limit, avoiding
    partial-tile weight re-reads and letting non-INT8 batches unpack only the
    active expert slice without holding gate and down weights together.
    """
    n_experts = len(lengths)
    i = 0
    offset = 0
    while i < n_experts:
        if lengths[i] == 0:
            i += 1
            continue
        if lengths[i] > limit:
            yield i, i + 1, offset, lengths[i], None
            offset += lengths[i]
            i += 1
            continue
        e_lo = i
        e_hi = i + 1
        chunk_rows = 0
        while i < n_experts and chunk_rows + lengths[i] <= limit:
            if lengths[i]:
                chunk_rows += lengths[i]
                e_hi = i + 1
            i += 1
        yield e_lo, e_hi, offset, chunk_rows, lengths[e_lo:e_hi]
        offset += chunk_rows


def _unpack_experts(fmt, parts, options, bank):
    # The two workspaces live on the compute stream. A large expert may be tiled and
    # use both matrices at the same time. Never share one buffer between gate and down.
    stats = options.expert_stats
    if (stats is not None and stats.io.enabled and fmt in DIRECT_FORMATS
            and parts[0].is_cuda and parts[0].ndim == 3 and not turing(parts[0].device)):
        from .unpack import fast_unpack
        q = parts[0]
        shape = (options.experts_per_batch, q.shape[1], q.shape[2] * 2)
        scratch = stats.io.workspace.get(bank)
        if scratch is None or scratch.shape != shape or scratch.device != q.device:
            if stats.io.scratch_stop:
                return unpack(fmt, parts)
            try:
                scratch = q.new_empty(shape, dtype=torch.bfloat16)
                stats.io.workspace[bank] = scratch
            except torch.cuda.OutOfMemoryError:
                stats.io.scratch_stop = True
                stats.io.workspace.clear()
                stats.io.shed_gpu()
                return unpack(fmt, parts)
        output = fast_unpack(fmt, parts, out=scratch[:q.shape[0]])
        if output is not None:
            return output
    return unpack(fmt, parts)


def _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                      options, limit, acc):
    idx = tokens[begin:end]
    fp8 = isinstance(head, ada_fp8.FP8Head)
    fuse_gate = (gate.fmt == "int8_tensorwise" and options.fast_grouped_mm
                 and can_use_int8_grouped_mm(head.device, gs))
    fuse_down = (down.fmt == "int8_tensorwise" and options.fast_grouped_mm
                 and can_use_int8_grouped_mm(head.device, ds))
    fuse_rot = down.fmt == "int8_tensorwise" and down.rotated and options.fast_grouped_mm
    for lo, hi, offset, count, sizes in _expert_chunks(lengths, limit):
        gs_sub = _slice_bank(gate.fmt, gs, lo, hi)
        ds_sub = _slice_bank(down.fmt, ds, lo, hi)
        # One oversized expert can span several token tiles. Unpack it
        # only once. Normal groups can release gate weights before down.
        wg = None if fp8 or fuse_gate else _unpack_experts(gate.fmt, gs_sub, options, 0)
        wd = None
        for sub in range(0, count, limit):
            start = offset + sub
            stop = min(start + limit, offset + count)
            take = idx[start:stop]
            groups = prepare_groups(sizes if sizes is not None else (stop - start,))
            if fp8:
                route = weights[begin + start:begin + stop]
                if ada_fp8.expert_chunk(head, gs_sub, ds_sub, groups, take, route, acc):
                    continue
                if wg is None:
                    wg = _unpack_experts(gate.fmt, gs_sub, options, 0)
                inp = rotate(head.raw.index_select(0, take))
            else:
                inp = head.index_select(0, take)
            if fuse_gate:
                pair = grouped_mm_int8(inp, gs_sub[0], gs_sub[1], groups, fast=True)
            else:
                pair = grouped_mm(inp, wg, groups, fast=options.fast_grouped_mm)
            del inp
            if stop == offset + count:
                del wg
            if fuse_rot:
                args = swiglu7_rotate(pair, fast=True)
            else:
                hidden = swiglu7(pair, fast=options.fast_grouped_mm)
                args = rotate(hidden) if down.rotated else hidden
                del hidden
            del pair
            if fuse_down:
                y = grouped_mm_int8(args, ds_sub[0], ds_sub[1], groups, fast=True)
            else:
                if wd is None:
                    wd = _unpack_experts(down.fmt, ds_sub, options, 1)
                y = grouped_mm(args, wd, groups, fast=options.fast_grouped_mm)
            scale = weights[begin + start:begin + stop]
            acc.index_add_(0, take, y.float().mul_(scale[:, None]))
            del args, y
        del wd


def _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias, *, limit):
    """Upfront all-head routing, in-place rotation, and continuous cross-head BankReader pipelining."""
    rows, H, d = src.shape
    E, batch = moe.num_experts, options.experts_per_batch
    gate, down = reader.gate, reader.down
    sort_dtype = torch.int16 if E <= 32767 else torch.int32
    tokens_by_head, weights_by_head, count_rows = [], [], []
    for h in range(H):
        interrupt()
        scores = torch.sigmoid(F.linear(src[:, h].float(), routing[h]))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        w = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        flat = ids.flatten()
        order = flat.to(sort_dtype).argsort(stable=True)
        count_rows.append(torch.bincount(flat, minlength=E))
        tokens_by_head.append((order // moe.top_k).to(torch.int32))
        weights_by_head.append(w.flatten()[order])
        del scores, flat, ids, order, w
    counts_all = torch.stack(count_rows).tolist()
    del count_rows

    # Rotate src in place in bounded chunks so we never allocate a second full [rows, H, d] tensor.
    fp8 = ada_fp8.can_group(src, gate, down, options.fast_grouped_mm)
    if gate.rotated and not fp8:
        for chunk in src.split(options.token_chunk):
            chunk.copy_(rotate(chunk))

    schedule = []
    for h in range(H):
        counts = counts_all[h]
        if options.expert_stats is not None:
            options.expert_stats.record(reader.layer_index, h, counts, batch)
        begin = 0
        had_any = False
        for i in range(0, E, batch):
            lengths = counts[i:i+batch]
            total = sum(lengths)
            if total:
                schedule.append((h, h*E + i, h*E + min(E, i+batch), lengths, begin, begin + total))
                begin += total
                had_any = True
        if not had_any:
            out[:, h].zero_()

    raw_spans = [(lo, hi) for _, lo, hi, _, _, _ in schedule]
    cur_h = -1
    acc = head = tokens = weights = None
    events = []
    for (gs, ds), (h, lo, hi, lengths, begin, end) in zip(reader.batches(raw_spans), schedule, strict=True):
        if h != cur_h:
            if cur_h >= 0:
                out[:, cur_h].copy_(acc)
                del acc
                tokens_by_head[cur_h] = weights_by_head[cur_h] = None
            interrupt()
            cur_h = h
            head = src[:, h]
            if fp8:
                head = ada_fp8.rotate_fp8_rows(head) or rotate(head)
            tokens = tokens_by_head[h]
            weights = weights_by_head[h]
            acc = torch.zeros(rows, d, device=src.device, dtype=torch.float32)
        if len(events) >= 2:
            events.pop(0).synchronize()
        _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                          options, limit, acc)
        if reader.pool is not None:
            events.append(torch.cuda.current_stream(src.device).record_event())
        del gs, ds
    if cur_h >= 0:
        out[:, cur_h].copy_(acc)
        del acc
    return out.flatten(1)


def _heads(moe, options, interrupt, reader, src, out, routing, bias, *, limit=None):
    """Low-VRAM one-head-at-a-time streaming path; pipelines across heads when VRAM headroom allows."""
    rows, H, d = src.shape
    E, batch = moe.num_experts, options.experts_per_batch
    gate, down = reader.gate, reader.down
    headroom = _cuda_headroom(src.device) if src.is_cuda and reader.pool is not None and H > 1 else 0
    if headroom >= max(4 * _GIB, rows * 64 * 1024 + 2 * _GIB):
        triton_swiglu = can_use_triton_swiglu(src.device, src.dtype)
        eff_limit = (limit if limit is not None
                     else min(16384, max(2048, options.token_chunk * (32 if triton_swiglu else 8))))
        if options.expert_stats is not None:
            options.expert_stats.expert_rows = max(options.expert_stats.expert_rows, eff_limit)
        return _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias, limit=eff_limit)
    if limit is None:
        limit = max(2048, options.token_chunk * 8)
        # Keep attention and the expert transfer group unchanged. Long direct-read
        # clips can fill the GPU with fewer launches by batching more routed
        # rows between the same two expert weight transfers.
        stats = options.expert_stats
        if (batch == 8 and limit < 8192 and rows * moe.top_k >= E * 2048 and headroom >= 2 * _GIB
                and gate.fmt == down.fmt and gate.fmt in DIRECT_FORMATS and options.dmd2 is None
                and stats is not None and stats.expand_cache and stats.io.enabled
                and stats.io.mode == "nvme_dynamic" and options.fast_grouped_mm
                and can_use_triton_swiglu(src.device, src.dtype)):
            limit = 8192
            if stats.step == 0 and reader.layer_index == stats.layers[0]:
                logging.getLogger(__name__).info("MAGI-2 %s expert rows per launch: %d (token chunk %d)",
                                                 gate.fmt, limit, options.token_chunk)
    if options.expert_stats is not None:
        options.expert_stats.expert_rows = max(options.expert_stats.expert_rows, limit)
    sort_dtype = torch.int16 if E <= 32767 else torch.int32
    fp8 = ada_fp8.can_group(src, gate, down, options.fast_grouped_mm)
    for h in range(H):
        interrupt()
        head = src[:, h]
        scores = torch.sigmoid(F.linear(head.float(), routing[h]))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        weights = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        flat = ids.flatten()
        order = flat.to(sort_dtype).argsort(stable=True)
        counts = torch.bincount(flat, minlength=E).tolist()
        if options.expert_stats is not None:
            options.expert_stats.record(reader.layer_index, h, counts, batch)
        tokens, weights = order // moe.top_k, weights.flatten()[order]
        del scores, flat, ids, order
        if fp8:
            head = ada_fp8.rotate_fp8_rows(head) or rotate(head)
        elif gate.rotated:
            head = rotate(head)
        acc = torch.zeros(rows, d, device=src.device, dtype=torch.float32)
        spans = [(h*E+i, h*E+min(E, i+batch)) for i in range(0, E, batch) if any(counts[i:i+batch])]
        begin = 0
        # A small queue of CUDA events prevents an unbounded backlog of GPU staging buffers.
        events = []
        for (gs, ds), (lo, hi) in zip(reader.batches(spans), spans, strict=True):
            lengths = counts[lo-h*E:hi-h*E]
            end = begin + sum(lengths)
            if len(events) >= 2:
                events.pop(0).synchronize()
            _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                              options, limit, acc)
            if reader.pool is not None:
                events.append(torch.cuda.current_stream(src.device).record_event())
            del gs, ds
            begin = end
        out[:, h].copy_(acc)
        del acc, head
    return out.flatten(1)


def _heads_int8_high_vram(moe, options, interrupt, reader, src, out, routing, bias):
    """High-VRAM INT8 path: upfront all-head routing, in-place rotation, and cross-head pipelining."""
    triton_swiglu = can_use_triton_swiglu(src.device, src.dtype)
    limit = min(16384, max(2048, options.token_chunk * (32 if triton_swiglu else 8)))
    return _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias, limit=limit)


def _norm_modality_inplace(norm, x, sizes, token_chunk):
    """Apply RMSNorm in place per modality slice, using fused CUDA RMSNorm when available."""
    w_all = norm.weight.view(norm.num_modality, -1)
    start = 0
    for i, size in enumerate(sizes):
        if not size:
            continue
        sl = slice(start, start + size)
        w = w_all[i if norm.num_modality > 1 else 0]
        if fast_rms_norm(x[sl], w, norm.eps, norm.out_dtype or x.dtype, out=x[sl]) is None:
            for off in range(0, size, token_chunk):
                sub = slice(start + off, start + min(size, off + token_chunk))
                n = sub.stop - sub.start
                counts = [n if j == i else 0 for j in range(len(sizes))]
                x[sub].copy_(norm(x[sub], counts))
        start += size


def _mlp(module, x, ctx, options, interrupt, staging=None, *, on_consumed=None, reuse_split=False):
    _norm_modality_inplace(module.pre_norm, x, ctx.sizes, options.token_chunk)
    if isinstance(module, m.MLP):
        return _ffn(x, module.gate_up_proj, module.down_proj, ctx.sizes, options)
    pre_rotated = options.dmd2 is None and all(
        p.matrix.fmt == "int8_tensorwise" and p.matrix.rotated
        for p in (module.split_linear, module.shared_gate_up_proj, module.modality_gate_up_proj)
    )
    if pre_rotated:
        for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
            x[sl].copy_(rotate(x[sl]))
    routed = _experts(module.moe_mlp, module.split_linear(x, options.token_chunk, rotated=pre_rotated),
                      options, interrupt, staging=staging, on_consumed=on_consumed, reuse_split=reuse_split)
    routed = module.merge_linear(routed, options.token_chunk)
    shared = _ffn(x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options,
                  rotated=pre_rotated)
    _ffn(x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options,
         add_to=shared, rotated=pre_rotated)
    return routed.add_(shared)


def _attention(a, x, rope, ctx, options):
    """Bound FP32 Q/K normalization, rotary and gate work to a slice of the sequence."""
    H, G, D = a.num_heads_q, a.num_heads_kv, a.head_dim
    n_rows = len(x)
    gates = x.new_empty((n_rows, H), dtype=torch.float32)
    q = x.new_empty((n_rows, H, D))
    k = x.new_empty((n_rows, G, D))
    v = torch.empty_like(k)
    is_identity = getattr(ctx, "_is_identity", None)
    if is_identity is None:
        is_identity = bool(torch.equal(ctx.perm, torch.arange(n_rows, device=ctx.perm.device)))
        ctx._is_identity = is_identity
    pre_w = a.pre_norm.weight.view(a.pre_norm.num_modality, -1)
    # Construct Q/K/V directly in sequence order. Holding a second copy of
    # every token's unnormalized QKV is expensive at 720p.
    active = -1
    for sl, kind, sizes in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_qkv.num_modality > 1 else 0
        if idx != active:
            w = a.linear_qkv.weight_for(idx, x.device)
            active = idx
        pw = pre_w[kind if a.pre_norm.num_modality > 1 else 0]
        rows = fast_rms_norm(x[sl], pw, a.pre_norm.eps, a.pre_norm.out_dtype or x.dtype)
        if rows is None:
            rows = a.pre_norm(x[sl], sizes)
        gates[sl].copy_(a.linear_g(rows.float(), sizes).sigmoid_())
        raw = ada_fp8.linear(rotate(rows) if a.linear_qkv.matrix.rotated else rows, w)
        if a.linear_qkv.dmd2 is not None:
            a.linear_qkv.dmd2.add_(raw, rows, idx)
        if ada_fp8.fast_qk_norm_rope(raw, a, idx, rope, None if is_identity else ctx.perm,
                                     sl.start, q, k, v):
            del raw, rows
            continue
        qr, kr, vr = raw.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        pos = sl if is_identity else ctx.perm[sl]
        coord = rope[pos]
        q[pos] = m.apply_rope(a.q_norm(qr.reshape(-1, H, D), sizes), coord, q.dtype)
        k[pos] = m.apply_rope(a.k_norm(kr.reshape(-1, G, D), sizes), coord, k.dtype)
        v[pos] = vr.reshape(-1, G, D)
        del qr, kr, vr, raw, rows
    del w
    if options.attention_fn is None:
        attended = m.attention_with_sinks(q, k, v, a.sinks, ctx.valid, reuse_query=True)
    else:
        attended = options.attention_fn(q, k, v, a.sinks, ctx.valid)
    del q, k, v
    # x is scratch owned by this branch. Reuse it for the output projection.
    if (is_identity and a.linear_proj.num_modality == 1
            and a.linear_proj.dmd2 is None and not a.linear_proj.matrix.rotated
            and fast_attn_gate_mul_inplace(attended, gates)):
        w = a.linear_proj.weight_for(0, x.device)
        torch.mm(attended.flatten(1), w.T, out=x)
        return x
    active = -1
    for sl, kind, _ in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_proj.num_modality > 1 else 0
        if idx != active:
            w = a.linear_proj.weight_for(idx, x.device)
            active = idx
        src_att = attended[sl] if is_identity else attended[ctx.perm[sl]]
        part = src_att.float().mul_(gates[sl, :, None]).flatten(1).to(x.dtype)
        ada_fp8.linear(rotate(part) if a.linear_proj.matrix.rotated else part, w, x[sl])
        if a.linear_proj.dmd2 is not None:
            a.linear_proj.dmd2.add_(x[sl], part, idx)
    return x


def _branch_inputs(branch, s, sizes, token_chunk):
    """Keep the wide projections chunked but batch the independent 4x4 normalizations."""
    rows, streams, width = s.shape
    x = s.new_empty(rows, width)
    post = s.new_empty(rows, streams)
    logits = s.new_empty(rows, streams, streams, dtype=torch.float32)
    use_fast = (streams == 4 and s.is_cuda and s.dtype == torch.bfloat16 and s.is_contiguous())
    if use_fast:
        pre_all = s.new_empty(rows, streams, dtype=torch.float32)
        xn_buf = s.new_empty(min(rows, token_chunk), streams * width, dtype=torch.float32)
        fast_ok = True
        for sl, _, counts in chunks(sizes, token_chunk):
            n = sl.stop - sl.start
            xn = fast_rms_norm(s[sl].view(n, streams * width), None, 1e-6, torch.float32, out=xn_buf[:n])
            if xn is None:
                fast_ok = False
                break
            h = branch.proj(xn, counts) + branch.bias
            pre_s, post_s, res_s = h.split([streams, streams, streams * streams], dim=-1)
            pre_all[sl] = pre_s
            post[sl] = (2 * torch.sigmoid(post_s)).to(s.dtype)
            logits[sl] = res_s.view(n, streams, streams)
        del xn_buf
        if fast_ok and fast_mhc_mix(s, pre_all, x):
            del pre_all
        else:
            del pre_all
            fast_ok = False
        if not fast_ok:
            for sl, _, counts in chunks(sizes, token_chunk):
                post[sl], logits[sl], x[sl] = branch.project_streams(s[sl], counts)
    else:
        for sl, _, counts in chunks(sizes, token_chunk):
            post[sl], logits[sl], x[sl] = branch.project_streams(s[sl], counts)
    # Each iteration reduces only the stream axes. Do all 20 in FP32,
    # amortizing dispatch across modalities without enlarging the projections.
    res = s.new_empty(logits.shape)
    for src, dst in zip(logits.split(16384), res.split(16384)):
        dst.copy_(branch.sinkhorn(src))
    return post, res, x


def _mix_tiles(s, sizes, token_chunk, device, branch, update=None):
    """Stage only the independent residual rows. Keep all mixed tokens on the GPU.

    After attention, finish its residual update and form MLP inputs in the
    same visit. The updated rows can replace the consumed gates and output.
    """
    rows, streams, width = s.shape
    if update is None:
        post = s.new_empty((rows, streams), device=device)
        res = s.new_empty((rows, streams, streams), device=device)
        x = s.new_empty((rows, width), device=device)
    else:
        post, res, x = update
    # 8192 four-stream BF16 rows take 384 MiB. Keep the original inner
    # token chunks and modality boundaries for the projection kernels.
    tile_rows = max(token_chunk, (8192 // token_chunk) * token_chunk)
    tile = s.new_empty((min(rows, tile_rows), streams, width), device=device)
    for sl, _, counts in chunks(sizes, tile_rows):
        block = tile[:sl.stop - sl.start]
        block.copy_(s[sl], non_blocking=True)
        if update is not None:
            if not fast_mhc_post(block, x[sl], post[sl], res[sl]):
                for sub, _, _ in chunks(counts, token_chunk):
                    block[sub].copy_(m.HyperConnection.post(block[sub], x[sl][sub], post[sl][sub], res[sl][sub]))
            s[sl].copy_(block, non_blocking=True)
        if branch is not None:
            post[sl], res[sl], x[sl] = _branch_inputs(branch, block, counts, token_chunk)
    return post, res, x


def _offloaded_layer(layer, s, rope, ctx, options, interrupt, staging, on_consumed):
    interrupt()
    args = (s, ctx.sizes, options.token_chunk, rope.device)
    post, res, x = _mix_tiles(*args, layer.mhc_attn)
    attended = _attention(layer.attention, x, rope, ctx, options)
    del x
    interrupt()
    post, res, x = _mix_tiles(*args, layer.mhc_mlp, (post, res, attended))
    del attended
    out = _mlp(layer.mlp, x, ctx, options, interrupt, staging=staging,
               on_consumed=on_consumed, reuse_split=True)
    del x
    _mix_tiles(*args, None, (post, res, out))


@torch.inference_mode()
def run_layer(path, i, hidden, rope, ctx, cfg, options=Swap(), interrupt=lambda: None, cache=None,
              *, staging=None, on_consumed=None):
    """Update a contiguous, modality-sorted hidden state in place."""
    with safe_open(path, framework="pt", device="cpu") as f:
        with torch.device("meta"):
            layer = m.TransformerLayer(cfg, i)
        _load(f, layer, f"block.layers.{i}.", rope.device, cache, source=path)
        if options.expert_stats is not None and hasattr(layer.mlp, "moe_mlp"):
            layer.mlp.moe_mlp._layer_index = i
            layer.mlp.moe_mlp._layer_path = path
        if options.dmd2 is not None:
            options.dmd2.bind(layer, i, rope.device)
        s = hidden.view(len(hidden), layer.n, -1)
        if not hidden.is_cuda and rope.is_cuda:
            _offloaded_layer(layer, s, rope, ctx, options, interrupt, staging, on_consumed)
        else:
            for is_attn, branch in ((True, layer.mhc_attn), (False, layer.mhc_mlp)):
                interrupt()
                post, res, x = _branch_inputs(branch, s, ctx.sizes, options.token_chunk)
                out = (_attention(layer.attention, x, rope, ctx, options) if is_attn
                       else _mlp(layer.mlp, x, ctx, options, interrupt, staging=staging,
                                 on_consumed=on_consumed))
                del x
                if not fast_mhc_post(s, out, post, res):
                    for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                        s[sl].copy_(branch.post(s[sl], out[sl], post[sl], res[sl]))
                del out, res, post
        if options.expert_stats is not None:
            options.expert_stats.finish_layer(i)
    return hidden


class StreamingTransformer:
    def __init__(self, root, options, device, on_layer, interrupt, cfg=None, *, files=None):
        self.cfg = cfg or config().arch_config
        # A model loader can pass inspect_checkpoint's ordered result directly.
        self.files = inspect_checkpoint(root, self.cfg.num_layers) if files is None else list(files)
        if len(self.files) != self.cfg.num_layers + 1:
            raise ValueError(f"Expected MAGI-2 adapters and {self.cfg.num_layers} layer shards")
        ram = options.ram_cache_gb
        stats = options.expert_stats
        if stats is not None:
            ram = stats.io.reserve(ram, options.prefetch, device, batch=options.experts_per_batch,
                                   experts=self.cfg.moe_config.num_experts, probe=self.files[stats.layers[0]+1])
            if stats.io.format == "convrot_w4a4":
                # Probe before allocating the first layer or starting reader threads.
                ada_fp8.prepare(torch.device(device))
        flexible = (stats is not None and stats.expand_cache and stats.io.enabled
                    and stats.io.mode == "nvme_dynamic" and options.vram_cache_gb <= 4)
        self.cache = (HostCache(ram, options.vram_cache_gb, device, reserve_gb=6.75 if flexible else 8)
                      if ram or options.vram_cache_gb else None)
        if stats is not None:
            stats.io.bind_cache(self.cache, self.files[1:])
        self.options, self.on_layer, self.interrupt = options, on_layer, interrupt
        self._device = torch.device(device)
        self._staging = PinnedStaging() if (options.prefetch and self._device.type == "cuda") else None
        self._disk_plan = None
        with safe_open(self.files[0], framework="pt", device="cpu") as f:
            with torch.device("meta"):
                pre, post = m.PreAdapter(self.cfg), m.PostAdapter(self.cfg)
            self.pre = _load(f, pre, "pre_adapter.", device)
            self.post = _load(f, post, "post_adapter.", device)

    def close(self):
        if self._staging is not None:
            self._staging.clear()
            self._staging = None

    def _run_layers(self, hidden, rope, ctx):
        layer_files = self.files[1:]
        warm_enabled = self.options.prefetch and rope.is_cuda and supports_readahead()
        workers = readahead_workers(rope.device, self.cache) if warm_enabled else 1
        if self._disk_plan is None:
            step_ranges = [uncached_file_ranges(f) for f in layer_files] if warm_enabled else [[] for _ in layer_files]
            step_bytes = [sum(b - a for a, b in r) for r in step_ranges]
            total_bytes = sum(step_bytes)
            evict_uncached = bool(warm_enabled and total_bytes
                                  and total_bytes > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES))
            with ShardWarmer(warm_enabled and bool(total_bytes), workers=workers) as warmer:
                if step_ranges and step_ranges[0]:
                    warmer.schedule(layer_files[0], step_ranges[0], current_bytes=0)
                for i, file in enumerate(layer_files):
                    warmer.set_current(file, step_bytes[i])
                    if i + 1 < len(layer_files) and step_ranges[i + 1]:
                        warmer.schedule(layer_files[i + 1], step_ranges[i + 1], current_bytes=step_bytes[i])
                    run_layer(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt,
                              self.cache, staging=self._staging,
                              on_consumed=warmer.evict_consumed if evict_uncached else None)
                    # Avoid evicting an uncached tail if there is room for it.
                    fully_cached = (warm_enabled and not evict_uncached and self.cache is not None
                                    and not uncached_file_ranges(file, self.cache.tensors))
                    warmer.finish_layer(file, evict=evict_uncached or fully_cached)
                    self.on_layer()
            if self.cache:
                self.cache.frozen = True
            cached_keys = set(self.cache.tensors) if self.cache else None
            self._disk_plan = [
                (r, sum(b - a for a, b in r))
                for r in (uncached_file_ranges(f, cached_keys) for f in layer_files)
            ]
            return

        disk_indices = [i for i, (r, _) in enumerate(self._disk_plan) if r]
        total_disk = sum(b for _, b in self._disk_plan)
        evict_uncached = bool(warm_enabled and total_disk
                              and total_disk > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES))
        with ShardWarmer(warm_enabled and bool(disk_indices), workers=workers) as warmer:
            # Start warming the first uncached shard while cached layers execute.
            if disk_indices:
                u0 = disk_indices[0]
                warmer.schedule(layer_files[u0], self._disk_plan[u0][0], current_bytes=0)
            pos = 0
            for i, file in enumerate(layer_files):
                is_disk = pos < len(disk_indices) and disk_indices[pos] == i
                if is_disk:
                    warmer.set_current(file, self._disk_plan[i][1])
                if is_disk and pos + 1 < len(disk_indices):
                    u_next = disk_indices[pos + 1]
                    warmer.schedule(layer_files[u_next], self._disk_plan[u_next][0],
                                    current_bytes=self._disk_plan[i][1])
                run_layer(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt,
                          self.cache, staging=self._staging,
                          on_consumed=warmer.evict_consumed if (is_disk and evict_uncached) else None)
                if is_disk:
                    warmer.finish_layer(file, evict=evict_uncached)
                    pos += 1
                self.on_layer()

    @torch.inference_mode()
    def __call__(self, x, text, coords, modality, time_features, valid):
        ctx = m.ForwardContext(modality, valid)
        rope = self.pre.rope(coords)
        with residual_buffer(x, self.pre.width, self.options) as hidden:
            return self._forward(x, text, ctx, time_features, rope, hidden)

    def _forward(self, x, text, ctx, time_features, rope, hidden):
        size = self.options.token_chunk
        staging = (x.new_empty(size, self.pre.width, dtype=hidden.dtype)
                   if x.device != hidden.device else None)
        text_projection = None
        p = 0
        for sl, kind, sizes in chunks(ctx.sizes, size):
            idx = ctx.perm[sl]
            n = sizes[m.TEXT]
            dst = hidden[sl] if staging is None else staging[:sl.stop - sl.start]
            # Each token interval has one modality. Avoid nonzero() and
            # device synchronizations for the two empty modalities.
            if kind == m.TEXT:
                # The 480 MiB projection lives on the host. Transfer once
                # for all prompt chunks, then free it before the first block.
                if text_projection is None:
                    emb = self.pre.text_embedder
                    text_projection = emb.weight.to(x.device), emb.bias.to(x.device)
                dst.copy_(F.linear(text[p:p+n].float(), *text_projection))
            else:
                emb = self.pre.video_embedder if kind == m.VIDEO else self.pre.audio_embedder
                dst.copy_(emb(x[idx, :emb.in_features].float()))
            dst[:, :time_features.shape[1]] = time_features[idx]
            if staging is not None:
                hidden[sl].copy_(dst, non_blocking=True)
            p += n
        del text_projection, staging, dst
        stats = self.options.expert_stats
        # The NVMe reader has already checked the selected expert format.
        prefer_fast = (stats is not None and stats.expand_cache and stats.io.enabled
                       and stats.io.mode == "nvme_dynamic" and self.options.dmd2 is None
                       and self.options.fast_grouped_mm and self.options.prefetch
                       and x.is_cuda and len(hidden) >= 65536)
        if self.options.attention_fn is not None:
            self.options.attention_fn.begin_step()
        with sampler_cores(prefer_fast) as mask, ada_fp8.step_counts(x.device):
            if mask:
                stats.fast_cpus = mask.bit_count()
            if mask and stats.step == 0:
                logging.getLogger(__name__).info("MAGI-2 sampling on %d fast logical CPUs (scoped)", mask.bit_count())
            self._run_layers(hidden, rope, ctx)
        out = x.new_zeros(len(x), self.post.out_dim)
        for sl, kind, _ in chunks(ctx.sizes, size):
            if kind == m.TEXT:
                continue
            linear = self.post.final_linear_video if kind == m.VIDEO else self.post.final_linear_audio
            normed = m.rms_norm(hidden[sl].to(x.device, non_blocking=True), None, [], 1e-6, torch.float32)
            out[ctx.perm[sl], :linear.out_features] = linear(normed).to(out.dtype)
        return out

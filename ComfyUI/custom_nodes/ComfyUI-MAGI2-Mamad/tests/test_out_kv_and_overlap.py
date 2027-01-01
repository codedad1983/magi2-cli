"""Standalone verification for Task 26a (KV-group streamed out_kv quantization) and Task 26b (dual-stream async Parts.copy overlap, pinned kept, gated Spare).

Runs CPU bit-exactness and orchestration tests anywhere PyTorch is installed, and full CUDA kernel + dual-stream GPU tests when an NVIDIA card is available:
    python3 tests/test_out_kv_and_overlap.py
"""
import contextlib
import gc
import os
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace as NS

import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from engine import kernels as k, lora as L, mamad as M, mamad_check as check, parts as P, sparse as SP
from engine.layout import HEADS, LAYERS, STREAMS, WIDTH


@contextlib.contextmanager
def env(**pairs):
    old = {name: os.environ.get(name) for name in pairs}
    try:
        for name, val in pairs.items():
            if val is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = str(val)
        yield
    finally:
        for name, val in old.items():
            if val is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = val


def ref_had256(x):
    """Exact float32 reference of kernels/triton_src.py:_had on [..., 256]."""
    orig = x.shape
    y = x.float().reshape(-1, 256)
    for a, b, c in ((1, 4, 64), (4, 4, 16), (16, 4, 4)):
        y = y.reshape(-1, b, c)
        y = y.sum(1, keepdim=True) - 2.0 * y.flip(1)
    y = y.reshape(-1, 4)
    y = y.sum(1, keepdim=True) - 2.0 * y.flip(1)
    return (y.reshape(-1, 256) * 0.0625).view(orig)


def ref_quant_blocks(x, G=1024):
    """Exact CPU reference of kernels/triton_src.py:_quant_blocks_k."""
    T, D = x.shape
    if T == 0:
        return torch.empty((0, D), dtype=torch.int8, device=x.device), torch.empty((0, D // G), device=x.device)
    h = ref_had256(x.float().view(T, D // 256, 256)).view(T, D // G, G)
    s = h.abs().amax(-1).clamp_min(1e-30) / 127.0
    q = torch.round(h * (1.0 / s)[..., None]).to(torch.int8).view(T, D)
    return q, s


# ---- CPU tests (run everywhere PyTorch is available)

def test_flags():
    with env(MAGI2_OUT_KV=None, MAGI2_ASYNC_COPY=None):
        assert P._flag("MAGI2_OUT_KV", True) is True
        assert P._flag("MAGI2_ASYNC_COPY", True) is True
    for off in ("0", "false", "False", "OFF", "no"):
        with env(MAGI2_OUT_KV=off):
            assert P._flag("MAGI2_OUT_KV", True) is False
    for on in ("1", "true", "ON", "yes", ""):
        with env(MAGI2_OUT_KV=on):
            assert P._flag("MAGI2_OUT_KV", True) is True
    print("cpu flags: OK")


def test_quant_kv_chunk_cpu():
    """Bit-exact equality of _quant_kv_chunk (zero-copy [m//2, 2048] view) vs full [T, 8192] quant_blocks."""
    old_qb = k.quant_blocks
    k.quant_blocks = ref_quant_blocks
    try:
        gen = torch.Generator().manual_seed(7)
        for T in (0, 1, 128, 257, 1024):
            out = (torch.randn((T, 8192), generator=gen) * 3.0).bfloat16()
            q_full, s_full = ref_quant_blocks(out)
            q_stream = torch.empty_like(q_full)
            s_stream = torch.empty_like(s_full)
            for kv in range(8):
                q_c, s_c = P._quant_kv_chunk(out[:, kv * 1024:(kv + 1) * 1024])
                q_stream[:, kv * 1024:(kv + 1) * 1024] = q_c
                s_stream[:, kv] = s_c
            assert torch.equal(q_full, q_stream), f"INT8 mismatch for T={T}"
            assert torch.equal(s_full, s_stream), f"scale mismatch for T={T}"
    finally:
        k.quant_blocks = old_qb
    print("cpu quant_kv_chunk bit-exact: OK")


def test_lora_slice_1024_cpu():
    """Sliced K=1024->2048 LoRA accumulation matches full K=8192 Lora.down."""
    gen = torch.Generator().manual_seed(11)
    for rank in (32, 64):
        a = (torch.randn((rank, 8192), generator=gen) * 0.05).bfloat16()
        b = (torch.randn((WIDTH, rank), generator=gen) * 0.05).bfloat16()
        lora = L.Lora([(a, b)])
        out = (torch.randn((384, 8192), generator=gen) * 1.5).bfloat16()
        want = lora.down(out, [len(out), 0, 0])
        got = torch.zeros_like(want)
        buf = torch.zeros((len(out), 2048), dtype=torch.bfloat16)
        for kv in range(8):
            sliced = P._lora_slice_1024(lora, kv)
            buf[:, :1024] = out[:, kv * 1024:(kv + 1) * 1024]
            got.add_(sliced.down(buf, [len(out), 0, 0]))
        rel = float((got - want).norm() / want.norm().clamp_min(1e-12))
        assert rel < 1e-5, f"LoRA slice rel error {rel} for rank={rank}"
    print("cpu lora_slice_1024: OK")


def _run_mock_chosen_pairs(T, c_V, first_rows, with_lora=False, with_check=False, oom_in_ranges=False, oom_in_take_kv=False, overflow_kv=None, has_kv=True, rows_override=None):
    """Runs chosen_pairs on CPU with deterministic mocked near4/near4_kv/long_end kernels under MAGI2_OUT_KV=0 and =1."""
    V = c_V // 128 * 128
    n = M._up(T, 128)
    gen = torch.Generator().manual_seed(123 + T + first_rows)
    approx_ref = (torch.randn((V, 8192), generator=gen) * 2.0).bfloat16()
    exact_ref = (torch.randn((T, 8192), generator=gen) * 2.0).bfloat16()
    # Deterministic permutation of 0..V-1 per head
    perm_v = torch.stack([torch.randperm(V, generator=gen, dtype=torch.int32) for _ in range(64)])
    rest = torch.arange(V, n * 128, dtype=torch.int32)
    rest[T - V:] = -1
    order_base = torch.cat([perm_v, rest.expand(64, -1)], 1).contiguous()

    lora_out = None
    if with_lora:
        a = (torch.randn((32, 8192), generator=gen) * 0.04).bfloat16()
        b = (torch.randn((WIDTH, 32), generator=gen) * 0.04).bfloat16()
        lora_out = L.Lora([(a, b)])

    def make_clip():
        sp = SP.Sparse(SP.Choice("mamad", version="0.6", first=1), [1.0, 0.5, 0.0], 7.0, torch.zeros(T, 96), T - c_V)
        sp.error = None if with_check else 0.04
        # grid[1]*grid[2] produces first_frame == first_rows (when first_rows > 0)
        h_grid = max(1, first_rows // 128)
        w_grid = 128 if first_rows > 0 else 0
        return NS(T=T, V=c_V, sizes=[c_V, max(0, T - c_V), 0], grid=(max(1, c_V // max(1, h_grid * w_grid)), h_grid, w_grid), sparse=sp)

    def run_once(use_kv_flag):
        alloc_bf16 = []
        oom_state = {"take_kv": False, "overflow": False}
        long_seen = []
        lm_live = {"cur": 0, "max": 0}

        class TrackedLM:
            def __init__(self, room, groom, keep):
                self.room, self.groom, self.keep = room, groom, keep

        def make_tracked_lm(tt, d, room, groom):
            obj = TrackedLM(1000, 1000, dict(KCount=torch.full((8, tt.nb), 64.0), Next=torch.zeros(2, dtype=torch.int32)))
            lm_live["cur"] += 1
            lm_live["max"] = max(lm_live["max"], lm_live["cur"])
            weakref.finalize(obj, lambda: lm_live.__setitem__("cur", lm_live["cur"] - 1))
            return obj

        def fake_go(file, name, grid, threads, memory, *args):
            if name == "near4":
                tt, l, _q, _sq, perm_slice, _gate, _vs, _mu, out, kv = args
                # perm_slice is order[:, a:]; recover starting offset a from storage_offset
                a_off = perm_slice.storage_offset()
                rows_written = perm_v[kv * 8:(kv + 1) * 8, a_off:a_off + tt.nb * 128]
                for hh in range(8):
                    h = kv * 8 + hh
                    r = rows_written[hh].long()
                    out[r, h * 128:(h + 1) * 128] = approx_ref[r, h * 128:(h + 1) * 128]
                alloc_bf16.append(tuple(out.shape))
            elif name == "near4_kv":
                tt, l, _q, _sq, perm_slice, _gate, _vs, _mu, out_kv, kv, out_heads, head_base = args
                assert out_heads == 8 and head_base == kv * 8 and out_kv.shape == (V, 1024)
                if oom_in_ranges and kv == 1 and tt.nb * 128 > 9216:
                    raise torch.cuda.OutOfMemoryError("mock range OOM")
                if overflow_kv is not None and kv == overflow_kv and not oom_state["overflow"]:
                    oom_state["overflow"] = True
                    l.keep["Next"][0] = int(l.room) + 10
                    return
                a_off = perm_slice.storage_offset()
                rows_written = perm_v[kv * 8:(kv + 1) * 8, a_off:a_off + tt.nb * 128]
                for hh in range(8):
                    h = kv * 8 + hh
                    r = rows_written[hh].long()
                    out_kv[r, hh * 128:(hh + 1) * 128] = approx_ref[r, h * 128:(h + 1) * 128]
                alloc_bf16.append(tuple(out_kv.shape))
            elif name == "long_":
                part, _g = args[0], args[1]
                long_seen.append((part.nb, _g.groups))
            elif name == "long_end":
                part, _g, perm, gate_arg, _vs, _mu, out = args
                # gate_arg may be a slice gate[base:base+count] in _exact_stream!
                base = gate_arg.storage_offset() // 64
                blocks = _g.groups // 4
                for h in range(64):
                    p_row = perm[h, part.nb * 128:(part.nb + blocks) * 128]
                    valid = p_row[p_row >= 0].long()
                    if len(valid):
                        out[valid, h * 128:(h + 1) * 128] = exact_ref[valid + base, h * 128:(h + 1) * 128]
                alloc_bf16.append(tuple(out.shape))

        old_attrs = {}
        def patch(mod, name, val):
            old_attrs[(mod, name)] = getattr(mod, name)
            setattr(mod, name, val)

        try:
            patch(k, "quant_blocks", ref_quant_blocks)
            patch(M, "has_near4_kv", lambda: has_kv)
            patch(M, "has_fn", lambda *a: False)                     # fake_go() knows only the kernels above: on an RTX 40, whose files really load here, quant_kv_strided would write nothing
            patch(M, "card", lambda: 40)
            patch(M, "first_frame", lambda clip: first_rows)
            patch(M, "value_matrix", lambda *a: torch.zeros(8, 128, 256, dtype=torch.bfloat16))
            patch(M, "pack_keys", lambda key, norm: (torch.zeros(8, n, 128, 128, dtype=torch.int8), torch.ones(8)))
            patch(M, "pack_values", lambda v: (torch.zeros(8, n, 128, 128, dtype=torch.int8), torch.ones(8, 128)))
            patch(M, "value_sizes", lambda *a: torch.zeros(64, n * 128))
            patch(M, "exact_rows", lambda *a: [(at, exact_ref[at:end]) for at, end in ((V, T), (0, first_rows)) if end > at])
            patch(M, "_directions", lambda kept, *a: vars(kept).update(R=torch.zeros(1), look=torch.zeros(1)))
            names = {nm: torch.zeros(1) for nm in "K V Kb Vb Sk Skb Bias Size SizeG Sink".split()}
            patch(M, "_tables", lambda *a: dict(t=M._struct(M.Tables, **names, T=T, Tn=n * 128, Vn=V, G=M._up(V // 32, 128) * 128, n=n, nb=V // 128), q=torch.zeros(1), sq=torch.zeros(1), vs=torch.zeros(1), mu=torch.zeros(1)))
            nb = V // 128
            mb, mb4 = M._up(nb, 128) * 128, M._up(nb * 4, 128) * 128
            patch(M, "_queries", lambda *a: [order_base.clone(), torch.zeros(64, mb, 128, dtype=torch.int8), torch.ones(64, mb), torch.zeros(64, nb), mb,
                                             torch.zeros(64, mb4, 128, dtype=torch.int8), torch.ones(64, mb4), torch.zeros(64, nb * 4), mb4])
            patch(M, "_thresholds", lambda *a: (torch.zeros(64), torch.zeros(64)))
            patch(M, "_lists", make_tracked_lm)
            patch(M, "_marks", lambda *a: NS())
            patch(M, "_choose", lambda *a: None)
            patch(M, "_go", fake_go)
            patch(M, "shares", lambda *a: (torch.full((64,), 0.1), torch.full((64,), 0.05)))
            patch(M, "table", lambda *a: M.SHARES)
            if rows_override is not None:
                real_rr = M.run_ranges
                patch(M, "run_ranges", lambda safe, packed, sinks, T_, V_, gate_, read_, chosen_, kept_, level_, take_, first_=0, rows=90112, **more:
                      real_rr(safe, packed, sinks, T_, V_, gate_, read_, chosen_, kept_, level_, take_, first_, rows_override, **more))

            # For check.exact_rows: return exact_ref[rows] (on first/tail) + approx_ref[rows] (on rest) so error == 0.0!
            def fake_exact_rows(*a):
                r = a[-1]
                expected = torch.empty((len(r), 8192), dtype=torch.bfloat16)
                for idx, rv in enumerate(r.tolist()):
                    expected[idx] = exact_ref[rv] if (rv < first_rows or rv >= V) else approx_ref[rv]
                return expected.float()
            patch(check, "exact_rows", fake_exact_rows)

            parts = P.Parts(128, waiting=0, device="cpu")
            parts.look = lambda force=False: None
            # Wrap parts.safe to inject one real OOM during take_kv lora_kv.down and verify idempotence (no double-add)
            real_safe = parts.safe
            lora_calls = [0]

            def hooked_safe(work, here=None):
                code = getattr(work, "__code__", None)
                if oom_in_take_kv and not oom_state["take_kv"] and lora_out is not None and code and "lora_kv" in (code.co_freevars or ()):
                    lora_calls[0] += 1
                    if lora_calls[0] == 2:
                        oom_state["take_kv"] = True
                        fired = [False]
                        def flaky():
                            if not fired[0]:
                                fired[0] = True
                                raise torch.cuda.OutOfMemoryError("mock take_kv OOM")
                            return work()
                        return real_safe(flaky, here)
                return real_safe(work, here)
            parts.safe = hooked_safe

            c = make_clip()
            pieces = parts.cut([c])[0]
            for p in pieces:
                p.g = torch.zeros((p.n, 64))
            layer = NS(i=2, sinks=torch.zeros(64), k_norm=torch.ones(1, 128), proj=lambda: (torch.zeros(1), torch.zeros(1)))
            whole = [torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1)]
            with env(MAGI2_OUT_KV="1" if use_kv_flag else "0"):
                res = P.chosen_pairs(parts, layer, c, whole, pieces, lora_out)
            gc.collect()
            assert lm_live["max"] <= 1 and lm_live["cur"] == 0, f"Duplicate live l/mk detected (use_kv={use_kv_flag}): {lm_live}"
            return res, c.sparse, alloc_bf16
        finally:
            for (mod, name), val in old_attrs.items():
                setattr(mod, name, val)

    res0, sp0, alloc0 = run_once(False)
    res1, sp1, alloc1 = run_once(True)
    x8_0, s8_0, low_0 = res0
    x8_1, s8_1, low_1 = res1
    assert torch.equal(x8_0, x8_1), "x8 mismatch between MAGI2_OUT_KV=0 and 1!"
    assert torch.equal(s8_0, s8_1), "s8 mismatch between MAGI2_OUT_KV=0 and 1!"
    if with_lora:
        # Exact rows [0..first) and [V..T) MUST be bit-exact; approx rows within FP32 accumulation tol
        if first_rows:
            assert torch.equal(low_0[:first_rows], low_1[:first_rows]), "LoRA first-frame exact rows mismatch!"
        if T > V:
            assert torch.equal(low_0[V:T], low_1[V:T]), "LoRA tail exact rows mismatch!"
        rel = float((low_0 - low_1).norm() / low_0.norm().clamp_min(1e-12))
        assert rel < 1e-5, f"LoRA rel error too high: {rel}"
    else:
        assert low_0 is None and low_1 is None
    if with_check:
        assert sp0.error == 0.0 and sp1.error == 0.0, (sp0.error, sp1.error)
    # Fault B check: rows [0..first_rows) must match exact_ref (NOT approx_ref)
    if first_rows:
        q_exp, s_exp = ref_quant_blocks(exact_ref[:first_rows])
        assert torch.equal(x8_1[:first_rows], q_exp) and torch.equal(s8_1[:first_rows], s_exp), "Fault B first-frame exactness violated!"
    # Tail check: rows [V..T) must match exact_ref
    if T > V:
        q_exp, s_exp = ref_quant_blocks(exact_ref[V:T])
        assert torch.equal(x8_1[V:T], q_exp) and torch.equal(s8_1[V:T], s_exp), "Tail exactness violated!"
    # Verify peak BF16 buffer shrank when has_kv=True
    if has_kv:
        max_elems_0 = max(a[0] * a[1] for a in alloc0)
        max_elems_1 = max(a[0] * a[1] for a in alloc1)
        assert max_elems_1 < max_elems_0, f"Expected smaller BF16 buffer: {max_elems_1} vs {max_elems_0}"
    return sp1


def test_chosen_pairs_cpu_matrix():
    # 1. Single clip + Fault B first frame
    _run_mock_chosen_pairs(T=2700, c_V=2560, first_rows=1024)
    # 2. References (> TAIL=2048 tail tokens) + large first frame (> TAIL=2048) + c.V % 128 != 0 + accuracy check
    _run_mock_chosen_pairs(T=5300, c_V=2610, first_rows=2304, with_check=True)
    # 3. Active LoRA + OOM retry during take_kv
    _run_mock_chosen_pairs(T=2900, c_V=2560, first_rows=1024, with_lora=True, oom_in_take_kv=True)
    # 4. Range OOM (step halving) + unequal tail span count transition + kept.room overflow retry (verifies max 1 live l/mk!)
    sp = _run_mock_chosen_pairs(T=20000, c_V=18432, first_rows=1024, oom_in_ranges=True, overflow_kv=2)
    assert sp.kept[2].step <= 9216, f"Expected step halving, got {sp.kept[2].step}"
    # 4b. Unequal span counts (668/667-style tail transition) + kept.room overflow: must NEVER hold 2 live l/mk simultaneously
    _run_mock_chosen_pairs(T=20000, c_V=18304, first_rows=1024, overflow_kv=1, rows_override=5000)
    # 5. Backwards-compatible fallback when cubin lacks near4_kv
    _run_mock_chosen_pairs(T=2700, c_V=2560, first_rows=1024, has_kv=False)
    print("cpu chosen_pairs (single, refs, Fault B, check.judge, LoRA, OOM/overflow/single-lm, fallback): OK")


def test_parts_cpu_multi_clip_and_oom():
    """Verifies Parts cut/lock/load/store/safe/close cleanly across multiple clips on CPU (no CUDA)."""
    c1 = NS(T=512, sizes=[384, 64, 64])
    c2 = NS(T=384, sizes=[256, 64, 64])
    parts = P.Parts(128, waiting=256, device="cpu", memory=lambda size: NS(data=torch.empty(size, dtype=torch.uint8), size=size, close=lambda: None))
    cut = parts.cut([c1, c2])
    assert len(cut) == 2 and len(cut[0]) == 4 and len(cut[1]) == 3
    waiting_pieces = [p for some in cut for p in some if p.room is not None]
    assert len(waiting_pieces) == 2
    for p in waiting_pieces:
        src = torch.randn((p.n, STREAMS * WIDTH), dtype=torch.bfloat16)
        parts.store(p, src)
        got = parts.load_slot(p)
        assert torch.equal(src, got)
        parts.release(p, got)
    parts.release_slots()
    # OOM retry in safe() evicts one on-card piece to RAM
    for p in (p for some in cut for p in some if p.room is None):
        p.s = torch.randn((p.n, STREAMS * WIDTH), dtype=torch.bfloat16)
    seen = []
    def trouble(layer, tries):
        seen.append(tries)
        if len(seen) < 3:
            raise torch.cuda.OutOfMemoryError("mock")
    parts.trouble = trouble
    parts.ram = staticmethod(lambda: 64.0)
    parts.safe(lambda: 42, cut[0][0])
    assert seen == [0, 1, 2] and parts.repeated == 2 and parts.waiting == 384
    parts.close()
    assert parts.ram_bytes == 0
    print("cpu parts multi-clip & OOM retry: OK")


# ---- CUDA tests (run on RTX 5090 / SM89 / SM86)

def test_cuda_triton_quant_and_lora():
    d = torch.device("cuda")
    gen = torch.Generator(d).manual_seed(42)
    for T in (256, 1025, 8192):
        out = (torch.randn((T, 8192), device=d, generator=gen) * 2.5).bfloat16()
        q_full, s_full = k.quant_blocks(out)
        q_stream = torch.empty_like(q_full)
        s_stream = torch.empty_like(s_full)
        for kv in range(8):
            q_c, s_c = P._quant_kv_chunk(out[:, kv * 1024:(kv + 1) * 1024])
            q_stream[:, kv * 1024:(kv + 1) * 1024] = q_c
            s_stream[:, kv] = s_c
        assert torch.equal(q_full, q_stream), f"CUDA INT8 mismatch at T={T}"
        assert torch.equal(s_full, s_stream), f"CUDA scale mismatch at T={T}"

    a = (torch.randn((64, 8192), device=d, generator=gen) * 0.04).bfloat16()
    b = (torch.randn((WIDTH, 64), device=d, generator=gen) * 0.04).bfloat16()
    lora = L.Lora([(a, b)])
    out = (torch.randn((4096, 8192), device=d, generator=gen) * 1.5).bfloat16()
    want = lora.down(out, [len(out), 0, 0])
    got = torch.zeros_like(want)
    buf = torch.zeros((len(out), 2048), dtype=torch.bfloat16, device=d)
    for kv in range(8):
        sliced = P._lora_slice_1024(lora, kv)
        buf[:, :1024] = out[:, kv * 1024:(kv + 1) * 1024]
        got.add_(sliced.down(buf, [len(out), 0, 0]))
    rel = float((got - want).norm() / want.norm().clamp_min(1e-12))
    assert rel < 1e-4, f"CUDA LoRA slice rel error {rel}"
    print("cuda triton quant_blocks (bit-exact) & lora_in: OK")


def _cuda_mini_layer(gen, i=2, moe=True, mods=1, with_lora=False):
    from engine.selftest import _layer
    d = gen.device
    layer = _layer(gen, moe, mods, lora=with_lora)
    layer.i = i
    layer.mixers = [((torch.randn((mods, 24, STREAMS * WIDTH), device=d, generator=gen) / 150).contiguous(),
                     torch.randn(24, device=d, generator=gen).float().contiguous()) for _ in range(2)]
    if moe:
        layer.router = (torch.randn((HEADS * 256, 512), device=d, generator=gen) / 16).bfloat16().contiguous()
        layer.bias = (torch.randn(HEADS * 256, device=d, generator=gen) / 10).contiguous()
    return layer


def _cuda_mini_clip(gen, V, refs_v=0, audio=256, text=64, first_h=16, first_w=64, mamad_on=True):
    d = gen.device
    S = V + refs_v
    sizes = [S, audio, text]
    T = sum(sizes)
    angle = torch.randn((T, 48), device=d, generator=gen) * 3.0
    rope = torch.cat((angle.sin(), angle.cos()), 1).contiguous()
    t_frames = max(1, V // (first_h * first_w))
    c = NS(T=T, V=V, A=audio, S=S, sizes=sizes, grid=(t_frames, first_h, first_w), rope=rope, sparse=None)
    if mamad_on:
        c.sparse = SP.Sparse(SP.Choice("mamad", version="0.6", first=1), [1.0, 0.5, 0.0], 7.0, rope, audio + text)
        c.sparse.error = 0.04
        c.sparse.begin(0.9)
    return c


def test_cuda_out_kv_and_async_overlap():
    d = torch.device("cuda")
    if M.ready(d) is not None:
        print(f"cuda mamad skipped: {M.ready(d)}")
        return
    if not M.has_near4_kv():
        print("cuda near4_kv skipped: engine/mamad_near*.cubin not rebuilt yet (see handover doc)")
        return

    gen = torch.Generator(d).manual_seed(99)
    # 1. Bit-exactness & peak VRAM reduction of chosen_pairs with MAGI2_OUT_KV=0 vs 1 (single clip, refs+FaultB, active LoRA)
    for label, V, refs_v, with_lora in (("single", 16384, 0, False), ("refs+FaultB", 16384, 2500, False), ("active_LoRA", 16384, 512, True)):
        layer = _cuda_mini_layer(gen, i=2, moe=True, mods=1, with_lora=with_lora)
        c0 = _cuda_mini_clip(gen, V=V, refs_v=refs_v, mamad_on=True)
        c1 = _cuda_mini_clip(gen, V=V, refs_v=refs_v, mamad_on=True)
        c1.rope = c0.rope.clone()
        n = k.cdiv(c0.T, 128)
        q = torch.randint(-120, 121, (64, n * 128, 128), dtype=torch.int8, device=d, generator=gen)
        sq = (torch.rand((64, n * 128), device=d, generator=gen) + 0.1) * 0.05
        key = (torch.randn((8, c0.T, 128), device=d, generator=gen) * 0.5).bfloat16()
        v = (torch.randn((8, c0.T, 128), device=d, generator=gen) * 0.5).bfloat16()
        g_all = torch.randn((c0.T, 64), device=d, generator=gen)
        lora_out = layer.lora.get("attention.linear_proj")

        def run_cp(c, flag_kv, flag_async):
            parts = P.Parts(1024, waiting=2048, device="cuda")
            parts.look = lambda force=False: None
            pieces = parts.cut([c])[0]
            for p in pieces:
                p.g = g_all[p.a:p.b].clone()
            whole = [q.clone(), sq.clone(), key.clone(), v.clone()]
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(d)
            before = M._thresholds                                   # at this small size, what comes up to here sets the peak in both paths. 30 s at 1280x720: 8.9 instead of 11.0 GB, none of it before
            M._thresholds = lambda *a: (before(*a), torch.cuda.reset_peak_memory_stats(d))[0]
            with env(MAGI2_OUT_KV=flag_kv, MAGI2_ASYNC_COPY=flag_async, MAGI2_MAMAD_FAST="0"):      # the fast kernels round 1 of a million values the other way, see test_mamad_lossless.py
                res = P.chosen_pairs(parts, layer, c, whole, pieces, lora_out)
            M._thresholds = before
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated(d)
            repeated = parts.repeated
            res_cpu = tuple(None if t is None else t.cpu() for t in res)
            del res, whole, pieces
            parts.close()
            torch.cuda.empty_cache()
            return res_cpu, peak, repeated

        (x8_0, s8_0, low_0), peak0, rep0 = run_cp(c0, "0", "0")
        (x8_1, s8_1, low_1), peak1, rep1 = run_cp(c1, "1", "0")
        assert rep0 == 0 and rep1 == 0, f"Unexpected OOM retries ({label}): {rep0}, {rep1}"
        assert torch.equal(x8_0, x8_1), f"CUDA chosen_pairs x8 mismatch ({label})!"
        assert torch.equal(s8_0, s8_1), f"CUDA chosen_pairs s8 mismatch ({label})!"
        if with_lora:
            rel = float((low_0 - low_1).norm() / low_0.norm().clamp_min(1e-12))
            assert rel < 1e-4, f"CUDA chosen_pairs LoRA rel error {rel} ({label})"
        assert peak1 < peak0, f"Expected lower peak VRAM ({label}): {peak1 / 1e6:.1f} MB vs {peak0 / 1e6:.1f} MB"
        print(f"cuda chosen_pairs {label}: bit-exact OK (peak {peak0 / 1e6:.1f} -> {peak1 / 1e6:.1f} MB)")

    # 2. Full attention() + Parts dual-stream async overlap + pinned kept (2 consecutive steps) + multi-clip + OOM retry + gated Spare
    for label, moe, mods, n_clips, with_lora in (
        ("moe_single_mamad", True, 1, 1, False),
        ("moe_two_prompts", True, 1, 2, False),
        ("non_moe_layer0", False, 3, 1, False),
        ("moe_with_lora", True, 1, 1, True),
    ):
        layer = _cuda_mini_layer(gen, i=2 if moe else 0, moe=moe, mods=mods, with_lora=with_lora)
        clips_base = [_cuda_mini_clip(gen, V=3072, refs_v=256 if j == 0 else 0, mamad_on=moe) for j in range(n_clips)]
        init_streams = [torch.randn((c.T, STREAMS * WIDTH), dtype=torch.bfloat16, device=d, generator=gen) for c in clips_base]
        init_last = [(torch.randn((c.T, WIDTH), dtype=torch.bfloat16, device=d, generator=gen),
                      torch.randn((c.T, 4), dtype=torch.bfloat16, device=d, generator=gen),
                      torch.randn((c.T, 16), dtype=torch.bfloat16, device=d, generator=gen)) for c in clips_base]

        def run_attn_two_steps(flag_kv, flag_async, inject_oom=False, fast="1"):
            look_calls = [0]
            parts = P.Parts(1024, waiting=2048, device="cuda")
            model_stub = NS(look=lambda lyr: look_calls.__setitem__(0, look_calls[0] + 1))
            parts.layer = layer.i
            clips = []
            for c in clips_base:
                sp = SP.Sparse(SP.Choice("mamad", version="0.6", first=1), [1.0, 0.5, 0.0], 7.0, c.rope, c.sizes[1] + c.sizes[2]) if c.sparse else None
                if sp is not None:
                    sp.error = 0.04
                clips.append(NS(**{**vars(c), "sparse": sp}))
            cut = parts.cut(clips)
            if inject_oom:
                hit = [0]
                def trouble(lyr, tries):
                    if hit[0] < 2:
                        hit[0] += 1
                        raise torch.cuda.OutOfMemoryError("mock cuda oom")
                parts.trouble = trouble
            outs = []
            with env(MAGI2_OUT_KV=flag_kv, MAGI2_ASYNC_COPY=flag_async, MAGI2_MAMAD_FAST=fast):
                parts.look = parts._make_look(model_stub)
                for step_i, level in enumerate((0.9, 0.5)):
                    for j, (c, pieces) in enumerate(zip(clips, cut)):
                        if c.sparse:
                            c.sparse.begin(level)
                        for p in pieces:
                            parts.store(p, init_streams[j][p.a:p.b].clone())
                            if moe and step_i == 1:
                                # Exercise modified-stream D2H in Loop 1 begin() (mix_both) as well as mix_in on step 0
                                p.last = tuple(t[p.a:p.b].clone() for t in init_last[j])
                            else:
                                p.last = None
                        P.attention(parts, layer, c, pieces)
                        if c.sparse and step_i == 0 and flag_async == "1":
                            # Verify s.kept tensors are pinned on host after step 1
                            parts._drain_async()
                            for v_t in vars(c.sparse.kept[layer.i]).values():
                                if torch.is_tensor(v_t):
                                    assert v_t.is_pinned(), "s.kept tensor should be pinned in async mode!"
                        final_s = torch.cat([parts.load(p).clone() for p in pieces], 0)
                        outs.append(final_s)
            parts._drain_async()
            torch.cuda.synchronize()
            assert not parts._slots and not parts._d2h_pending and not parts._prefetched and not parts._active_slot
            parts.timed()
            parts.close()
            return outs, look_calls[0], parts.copy_seconds

        outs_00, looks_00, sec_00 = run_attn_two_steps("0", "0")
        outs_10, looks_10, sec_10 = run_attn_two_steps("1", "0")
        outs_11, looks_11, sec_11 = run_attn_two_steps("1", "1")
        outs_oom, _, _ = run_attn_two_steps("1", "1", inject_oom=True)
        slow = [run_attn_two_steps(kv, "0", fast="0")[0] for kv in ("0", "1")]                  # both paths without the fast kernels
        for a, b, c_, d_, whole, by_head in zip(outs_00, outs_10, outs_11, outs_oom, *slow):
            if with_lora:
                assert torch.allclose(a.float(), b.float(), atol=5e-2, rtol=1e-2)
                assert torch.equal(b, c_), f"Async overlap must be bit-exact with sync ({label})!"
                assert torch.equal(c_, d_), f"OOM retry must be bit-exact ({label})!"
            else:
                assert torch.equal(whole, by_head), f"out_kv must be bit-exact ({label})!"
                rel, off = float((a.float() - b.float()).norm() / a.float().norm()), int((a != b).sum())
                assert rel < 5e-5, f"out_kv with the fast kernels: relative difference {rel} ({label})"          # only one of the two paths has quant_kv_strided, which rounds 1 value of a million by one step the other way
                print(f"cuda attention {label}: with the fast kernels {off} of {a.numel()} values differ, relative {rel:.1e}")
                assert torch.equal(b, c_), f"async overlap must be bit-exact ({label})!"
                assert torch.equal(c_, d_), f"OOM retry must be bit-exact ({label})!"
        print(f"cuda attention {label}: bit-exact OK (Spare calls {looks_00} -> {looks_11}, copy_s {sec_00:.3f} -> {sec_11:.3f})")


def main():
    torch.set_grad_enabled(False)
    test_flags()
    test_quant_kv_chunk_cpu()
    test_lora_slice_1024_cpu()
    test_chosen_pairs_cpu_matrix()
    test_parts_cpu_multi_clip_and_oom()
    if torch.cuda.is_available():
        test_cuda_triton_quant_and_lora()
        test_cuda_out_kv_and_async_overlap()
    else:
        print("CUDA not available on this host: CUDA-gated tests skipped (ready for GPU host).")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()

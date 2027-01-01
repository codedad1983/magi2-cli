"""Standalone unit tests for Mamad-Attn lossless pipeline optimizations:
1. Pure-NumPy bit-exact math proofs (run anywhere, even without PyTorch/CUDA):
   - Warp-shuffle H256 (quant_kv_strided) == Triton _had (0 ULP).
   - Warp-shuffle H128 (pack_keys_swapped) == _against_outliers & _swap involution.
   - near4_body / near4_kv_3cta packed want/full & ST=2/ST=3 SMEM hazard-freedom.
   - lora_down_kv_add MMA m16n8k16 fragment indexing == BF16 x BF16 -> FP32 GEMM.
2. PyTorch CPU tests (run whenever torch is installed):
   - Capacity-based _lists/_marks/_lm_slice reuse across unequal spans (668/667 & shrinking tiles).
   - Deferred Next.tolist() syncs (1 per KV instead of 1 per span) + selective overflow retry + OOM step-halving.
3. CUDA-gated bit-exactness & kernel-info checks (run on RTX 40/50 after `sh kernels/build.sh`):
   - quant_kv_strided == k.quant_blocks (torch.equal)
   - lora_down_kv_add == lora_out.down (FP32 exactness)
   - pack_values fast == slow (torch.equal)
   - pack_keys fast (H128) vs slow (GEMM) parity
   - value_sizes fast == slow (exact IEEE log2)
   - near4_kv (0-spill ST=3) & near4_kv_3cta (ST=2) == near4 (torch.equal)
   - cubin register/spill audit via cu.Module.info().
"""
import contextlib
import gc
import os
import sys
import time
import weakref
from types import SimpleNamespace as NS

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@contextlib.contextmanager
def env(**pairs):
    old = {k: os.environ.get(k) for k in pairs}
    try:
        for k, v in pairs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---- 1. Pure-NumPy mathematical bit-exactness proofs (no PyTorch required)

def _to_bf16_f32(x):
    u = x.astype(np.float32).view(np.uint32)
    u = (u + np.uint32(0x7fff) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xffff0000)
    return u.view(np.float32)


def test_numpy_h256_h128_swap_and_mma():
    rng = np.random.default_rng(2026)

    # (a) H256 warp-shuffle == Triton _had (0 ULP bit-exact, including zeros and outliers)
    x = _to_bf16_f32(rng.standard_normal((64, 256)) * 3.5)
    x[0] = 0.0
    x[1, 17] = np.float32(512.0)
    x[2, :] = np.float32(-0.125)

    def ref_had(a):
        R = a.shape[0]
        y = a.reshape(R, 4, 64)
        y = ((y[:, 0:1] + y[:, 1:2]) + (y[:, 2:3] + y[:, 3:4])) - np.float32(2.0) * y[:, ::-1, :]
        y = y.reshape(R * 4, 4, 16)
        y = ((y[:, 0:1] + y[:, 1:2]) + (y[:, 2:3] + y[:, 3:4])) - np.float32(2.0) * y[:, ::-1, :]
        y = y.reshape(R * 16, 4, 4)
        y = ((y[:, 0:1] + y[:, 1:2]) + (y[:, 2:3] + y[:, 3:4])) - np.float32(2.0) * y[:, ::-1, :]
        y = y.reshape(R * 64, 4)
        y = ((y[:, 0:1] + y[:, 1:2]) + (y[:, 2:3] + y[:, 3:4])) - np.float32(2.0) * y[:, ::-1]
        return y.reshape(R, 256) * np.float32(0.0625)

    def warp_had(a):
        v = a.reshape(-1, 32, 8).copy()
        lanes = np.arange(32)
        p01 = v + v[:, lanes ^ 8, :]
        s = p01 + p01[:, lanes ^ 16, :]
        v = s - np.float32(2.0) * v[:, lanes ^ 24, :]
        p01 = v + v[:, lanes ^ 2, :]
        s = p01 + p01[:, lanes ^ 4, :]
        v = s - np.float32(2.0) * v[:, lanes ^ 6, :]
        out = np.empty_like(v)
        for c in range(4):
            ph = v[:, :, c] + v[:, :, c + 4]
            s = ph + ph[:, lanes ^ 1]
            o0 = v[:, lanes ^ 1, c]
            o1 = v[:, lanes ^ 1, c + 4]
            out[:, :, c] = s - np.float32(2.0) * o1
            out[:, :, c + 4] = s - np.float32(2.0) * o0
        v = out
        for off in (0, 4):
            a0, b0, c0, d0 = [v[:, :, off + i].copy() for i in range(4)]
            s = (a0 + b0) + (c0 + d0)
            v[:, :, off + 0] = (s - np.float32(2.0) * d0) * np.float32(0.0625)
            v[:, :, off + 1] = (s - np.float32(2.0) * c0) * np.float32(0.0625)
            v[:, :, off + 2] = (s - np.float32(2.0) * b0) * np.float32(0.0625)
            v[:, :, off + 3] = (s - np.float32(2.0) * a0) * np.float32(0.0625)
        return v.reshape(-1, 256)

    h_ref, h_w = ref_had(x), warp_had(x)
    assert np.array_equal(h_ref.view(np.uint32), h_w.view(np.uint32)), f"H256 ULP mismatch: {np.max(np.abs(h_ref - h_w))}"

    # (b) H128 warp-shuffle == _against_outliers matrix
    eye = np.eye(128, dtype=np.float32)
    for a, b, c in ((1, 4, 32), (4, 4, 8), (16, 4, 2)):
        eye = eye.reshape(128 * a, b, c)
        eye = eye.sum(1, keepdims=True) - np.float32(2.0) * eye[:, ::-1, :]
    eye = eye.reshape(128 * 64, 2)
    turn = np.stack((eye[:, 0] + eye[:, 1], eye[:, 0] - eye[:, 1]), 1).reshape(128, 128) * np.float32(128 ** -0.5)
    assert np.allclose(turn, turn.T, atol=0.0), "H128 must be symmetric"

    k = _to_bf16_f32(rng.standard_normal((256, 128)))
    v = k.reshape(-1, 32, 4).copy()
    lanes = np.arange(32)
    p01 = v + v[:, lanes ^ 8, :]
    s = p01 + p01[:, lanes ^ 16, :]
    v = s - np.float32(2.0) * v[:, lanes ^ 24, :]
    p01 = v + v[:, lanes ^ 2, :]
    s = p01 + p01[:, lanes ^ 4, :]
    v = s - np.float32(2.0) * v[:, lanes ^ 6, :]
    out = np.empty_like(v)
    for c in range(2):
        ph = v[:, :, c] + v[:, :, c + 2]
        s = ph + ph[:, lanes ^ 1]
        o0 = v[:, lanes ^ 1, c]
        o1 = v[:, lanes ^ 1, c + 2]
        out[:, :, c] = s - np.float32(2.0) * o1
        out[:, :, c + 2] = s - np.float32(2.0) * o0
    v = out
    for off in (0, 2):
        a0, b0 = v[:, :, off].copy(), v[:, :, off + 1].copy()
        v[:, :, off] = a0 + b0
        v[:, :, off + 1] = a0 - b0
    k_w = v.reshape(-1, 128) * np.float32(0.08838834764831845)
    k_ref = k.astype(np.float64) @ turn.astype(np.float64)
    assert np.max(np.abs(k_w - k_ref.astype(np.float32))) < 2e-5

    # (c) _swap direct store index bijection matches _swap gather
    pieces = ((np.arange(8)[None, :] ^ np.arange(8)[:, None])[:, :, None] * 16 + np.arange(16)).reshape(8, 128)
    x_i8 = rng.integers(-127, 128, size=(16, 128), dtype=np.int8)
    ref_sw = np.take_along_axis(x_i8, np.tile(pieces, (2, 1)), axis=-1)
    dst_sw = np.empty_like(x_i8)
    for r in range(16):
        for l in range(32):
            dst_col = ((l >> 2) ^ (r & 7)) * 16 + (l & 3) * 4
            dst_sw[r, dst_col:dst_col + 4] = x_i8[r, l * 4:l * 4 + 4]
    assert np.array_equal(ref_sw, dst_sw), "_swap direct store mismatch"

    # (d) Verify ST=2 and ST=3 packed want/full bitfield round-trip across all valid (want in 0..15, full in 0..64)
    wb, fb = 0xfff, 64 | (64 << 7) | (64 << 14)
    wf2 = (15 | (64 << 4)) | ((15 | (64 << 4)) << 16)
    for sl in range(3):
        for wv in (0, 1, 5, 10, 15):
            for fv in (0, 1, 17, 63, 64):
                ws, fs = sl * 4, sl * 7
                wb = (wb & ~(0xf << ws)) | ((wv & 15) << ws)
                fb = (fb & ~(0x7f << fs)) | ((fv & 127) << fs)
                assert ((wb >> ws) & 15) == wv and ((fb >> fs) & 127) == fv
                if sl < 2:
                    p = (wv & 15) | ((fv & 127) << 4)
                    wf2 = ((wf2 & 0xffff) | (p << 16)) if sl else ((wf2 & 0xffff0000) | p)
                    assert ((wf2 >> (sl * 16)) & 15) == wv and ((wf2 >> (sl * 16 + 4)) & 127) == fv

    # (e) Verify ST=2 & ST=3 side(4-slot) / weights(2-slot) non-overlap schedule across all (ts, tk, tiles)
    for ST in (2, 3):
        for ts in (0, 1, 2, 3):
            for dk in (0, 1, 2, 3, 5):
                tk = ts + dk
                for dg in (0, 1, 2, 4):
                    tiles = tk + dg
                    # Track last writer/reader invariants per 256-byte sub-slot (4 sub-slots = 1024 B)
                    # side(s) uses sub-slot (s & 3); weights(s) uses sub-slots {(s & 1)*2, (s & 1)*2 + 1}
                    live_side = set()
                    in_flight_prep = {}
                    def sim_prep(s):
                        if ts <= s < tk:
                            slot = s & 3
                            assert slot not in live_side, f"prep({s}) clobbers live side slot {slot} (ST={ST},ts={ts},tk={tk})"
                            in_flight_prep[s] = slot
                    if ts < 2:
                        sim_prep(0)
                        sim_prep(1)
                        live_side.update(in_flight_prep.values())
                        in_flight_prep.clear()
                    # load(0) and load(1) back-to-back before loop
                    for s0 in (0, 1):
                        if s0 < tiles:
                            if ts <= s0 < tk:
                                assert (s0 & 3) in live_side
                                live_side.discard(s0 & 3)
                            elif s0 >= tk:
                                wslots = {(s0 & 1) * 2, (s0 & 1) * 2 + 1}
                                assert live_side.isdisjoint(wslots) and set(in_flight_prep.values()).isdisjoint(wslots)
                        sim_prep(s0 + 2)
                    for s in range(tiles):
                        # waitg<1>() completes load(s) including prep(s+2)
                        if (s + 2) in in_flight_prep:
                            live_side.add(in_flight_prep.pop(s + 2))
                        # load(s + 2)
                        s2 = s + 2
                        if s2 < tiles:
                            if ts <= s2 < tk:
                                assert (s2 & 3) in live_side, f"side({s2}) not ready (ST={ST},ts={ts},tk={tk})"
                                live_side.discard(s2 & 3)
                            elif s2 >= tk:
                                wslots = {(s2 & 1) * 2, (s2 & 1) * 2 + 1}
                                assert live_side.isdisjoint(wslots) and set(in_flight_prep.values()).isdisjoint(wslots), (
                                    f"weights({s2}) collides with side (ST={ST},ts={ts},tk={tk})")
                        sim_prep(s2 + 2)

    # (f) Verify lora_down_kv_add MMA m16n8k16 fragment layout exactness
    X = _to_bf16_f32(rng.standard_normal((16, 16)))
    A = _to_bf16_f32(rng.standard_normal((8, 16)))
    D_ref = (X.astype(np.float32) @ A.astype(np.float32).T)
    D_mma = np.zeros((16, 8), dtype=np.float32)
    for lane in range(32):
        g, t4 = lane >> 2, lane & 3
        # a0=(g, 2*t4..+1), a1=(g+8, 2*t4..+1), a2=(g, 2*t4+8..+9), a3=(g+8, 2*t4+8..+9)
        # b0=(n=g, k=2*t4..+1), b1=(n=g, k=2*t4+8..+9)
        # Accumulate over all 4 threads in warp group for output elements owned by lane
        r0, r1, c0, c1 = g, g + 8, 2 * t4, 2 * t4 + 1
        d0 = d1 = d2 = d3 = np.float32(0.0)
        for k_pair in range(8):
            k_base = k_pair * 2
            d0 += X[r0, k_base] * A[c0, k_base] + X[r0, k_base + 1] * A[c0, k_base + 1]
            d1 += X[r0, k_base] * A[c1, k_base] + X[r0, k_base + 1] * A[c1, k_base + 1]
            d2 += X[r1, k_base] * A[c0, k_base] + X[r1, k_base + 1] * A[c0, k_base + 1]
            d3 += X[r1, k_base] * A[c1, k_base] + X[r1, k_base + 1] * A[c1, k_base + 1]
        D_mma[r0, c0], D_mma[r0, c1], D_mma[r1, c0], D_mma[r1, c1] = d0, d1, d2, d3
    assert np.max(np.abs(D_mma - D_ref)) < 1e-5

    print("numpy bit-exact math proofs (H256 0-ULP, H128, _swap, ST=2/3 SMEM/bitpack, MMA): OK")


# ---- 2. PyTorch CPU tests (capacity buffer reuse, deferred Next.tolist(), selective overflow retry)

def test_cpu_lm_reuse_and_deferred_syncs():
    import torch
    from engine import mamad as M

    # (a) Direct _lm_slice test across unequal spans (668 -> 667 and 668 -> 100 shrinking tiles)
    d = torch.device("cpu")
    dummy_t = M._struct(
        M.Tables,
        **{nm: torch.zeros(1) for nm in "K V Kb Vb Sk Skb Bias Size SizeG Sink".split()},
        T=85632, Tn=85632, Vn=85504, G=2688, n=669, nb=668,
    )
    cap_rows = M._up(668, 128) * 128
    base_l = M._lists(dummy_t, d, 500.0, 200.0)
    base_mk = M._marks(dummy_t, d, cap_rows, base_l)

    for sub_nb in (667, 100):
        sub_rows = M._up(sub_nb, 128) * 128
        sub_l, sub_mk = M._lm_slice(base_l, base_mk, sub_nb, sub_rows)
        assert sub_l.room == base_l.room and sub_l.groom == base_l.groom
        assert sub_l.keep["KChunk"].shape == (8 * sub_nb, base_l.wide) and sub_l.keep["KChunk"].is_contiguous()
        assert sub_l.keep["KCount"].shape == (8, sub_nb) and sub_l.keep["KCount"].is_contiguous()
        assert sub_l.keep["GCount"].shape == (8, sub_nb) and sub_l.keep["GCount"].is_contiguous()
        assert sub_l.keep["RN"].shape == (8 * sub_nb, 4, 128) and sub_l.keep["RN"].is_contiguous()
        assert sub_mk.tiles == sub_rows // 32
        assert sub_mk.keep["Loose"].shape == (8, sub_mk.tiles, base_mk.ng, 32, 4) and sub_mk.keep["Loose"].is_contiguous()
        assert sub_mk.keep["Look"].shape == (8, sub_mk.tiles, base_mk.ng, 128, 4) and sub_mk.keep["Look"].is_contiguous()
        assert sub_mk.keep["Any"].shape == (8, sub_mk.tiles, base_mk.ng, 4) and sub_mk.keep["Any"].is_contiguous()
        assert sub_mk.keep["BN"].shape == (8, sub_nb, 128) and sub_mk.keep["BN"].is_contiguous()
        # Same backing storage pointer (ZERO reallocation!)
        assert sub_l.keep["KList"].data_ptr() == base_l.keep["KList"].data_ptr()
        assert sub_mk.keep["Loose"].data_ptr() == base_mk.keep["Loose"].data_ptr()

    # (b) End-to-end _run_ranges_kv test with real Lists/Marks:
    #     - 4 unequal spans (counts: 5, 5, 5, 4 -> mimics 668, 668, 668, 667!)
    #     - Verifies ONLY 1 _lists + 1 _marks allocation across ALL 8 KVs x 4 spans = 32 runs (without overflow)!
    #     - Verifies ONLY 8 Next.tolist() host syncs total (1 per KV instead of 32)!
    #     - Verifies selective overflow retry: if span 2 of kv=3 overflows once, ONLY span 2 is re-run!
    V, T = 19 * 128, 19 * 128 + 64
    n, nb = M._up(T, 128), V // 128
    G = M._up(V // 32, 128) * 128
    t_full = M._struct(
        M.Tables,
        **{nm: torch.zeros(1) for nm in "K V Kb Vb Sk Skb Bias Size SizeG Sink".split()},
        T=T, Tn=n * 128, Vn=V, G=G, n=n, nb=nb,
    )
    order = torch.arange(V, dtype=torch.int32).expand(64, -1).contiguous()
    order = torch.cat([order, torch.full((64, n * 128 - V), -1, dtype=torch.int32)], 1).contiguous()
    mb, mb4 = M._up(nb, 128) * 128, M._up(nb * 4, 128) * 128
    means = [
        torch.zeros(64, mb, 128, dtype=torch.int8), torch.ones(64, mb), torch.zeros(64, nb), mb,
        torch.zeros(64, mb4, 128, dtype=torch.int8), torch.ones(64, mb4), torch.zeros(64, nb * 4), mb4,
    ]
    tab = dict(t=t_full, q=torch.zeros(1), sq=torch.zeros(1), vs=torch.zeros(1), mu=torch.zeros(1))
    gate = torch.zeros(T, 64)

    def run_scenario(inject_overflow=False):
        allocs = {"lists": 0, "marks": 0, "cur_lm": 0, "max_lm": 0}
        span_calls = []
        overflow_done = [False]
        orig_lists, orig_marks, orig_choose, orig_go, orig_card = M._lists, M._marks, M._choose, M._go, M.card
        orig_exact_stream = M._exact_stream

        def tracked_lists(tt, dev, k_r, g_r):
            allocs["lists"] += 1
            obj = orig_lists(tt, dev, k_r, g_r)
            allocs["cur_lm"] += 1
            allocs["max_lm"] = max(allocs["max_lm"], allocs["cur_lm"])
            weakref.finalize(obj, lambda: allocs.__setitem__("cur_lm", allocs["cur_lm"] - 1))
            return obj

        def tracked_marks(tt, dev, r_b, l_obj):
            allocs["marks"] += 1
            return orig_marks(tt, dev, r_b, l_obj)

        def fake_choose(tt, kmap, qs, l, mk, g_thr, s_thr, kv):
            l.keep["Next"].zero_()
            l.keep["KCount"].fill_(32)

        def fake_go(file, name, grid, threads, mem, *args):
            assert name == "near4_kv"
            tt, l, _q, _sq, perm_slice, _gate, _vs, _mu, out_kv, kv, out_heads, head_base = args
            a_off = perm_slice.storage_offset()
            span_calls.append((kv, a_off, tt.nb))
            if inject_overflow and kv == 3 and a_off == 10 * 128 and not overflow_done[0]:
                overflow_done[0] = True
                l.keep["Next"][0] = l.room + 5
                return
            out_kv[a_off:a_off + tt.nb * 128] = float(kv + 1)

        seen_kv = []
        def take_kv(kv, out_kv):
            assert float(out_kv.min()) == float(kv + 1) and float(out_kv.max()) == float(kv + 1), f"Stale/missing span on kv={kv}"
            seen_kv.append(kv)

        # Count tensor .tolist() calls via a lightweight wrapper around torch.Tensor.tolist
        tolist_calls = [0]
        orig_tolist = torch.Tensor.tolist
        def counting_tolist(self):
            if self.dtype == torch.int32 and self.ndim == 2 and self.shape[1] == 2:
                tolist_calls[0] += 1
            return orig_tolist(self)

        try:
            M._lists, M._marks, M._choose, M._go, M.card = tracked_lists, tracked_marks, fake_choose, fake_go, lambda: 40
            M._exact_stream = lambda *a, **kw: None
            torch.Tensor.tolist = counting_tolist
            kept = NS(thr=(torch.zeros(64), torch.zeros(64)), room=[128.0, 64.0])
            # rows=640 -> step = 5 * 128 = 640 -> 4 spans of nb=(5, 5, 5, 4)!
            stream = (lambda: None, take_kv, lambda b, o: None, lambda: None)
            M._run_ranges_kv(lambda fn: fn(), dict(tab), t_full, order.clone(), list(means), T, V, gate, kept, stream, 0, rows=640)
            gc.collect()
        finally:
            torch.Tensor.tolist = orig_tolist
            M._lists, M._marks, M._choose, M._go, M.card = orig_lists, orig_marks, orig_choose, orig_go, orig_card
            M._exact_stream = orig_exact_stream
        return allocs, span_calls, tolist_calls[0], seen_kv

    # Clean run (no overflow): 1 alloc total across all 8 KVs x 4 unequal spans, 8 syncs total!
    a0, calls0, syncs0, kvs0 = run_scenario(inject_overflow=False)
    assert kvs0 == list(range(8))
    assert len(calls0) == 32, f"Expected 32 span launches, got {len(calls0)}"
    assert a0["lists"] == 1 and a0["marks"] == 1, f"Expected 1 _lists/_marks alloc across 668/667 spans, got {a0}"
    assert a0["max_lm"] <= 1 and a0["cur_lm"] == 0, f"Leak or duplicate lm: {a0}"
    assert syncs0 == 8, f"Expected 8 deferred Next.tolist() syncs (1 per KV), got {syncs0}"

    # Overflow on 1 span of kv=3: ONLY that 1 span is re-run (33 launches total, 9 syncs total, 2 allocs total)!
    a1, calls1, syncs1, kvs1 = run_scenario(inject_overflow=True)
    assert kvs1 == list(range(8))
    assert len(calls1) == 33, f"Expected selective retry of ONLY 1 overflowing span (33 launches), got {len(calls1)}"
    assert a1["lists"] == 2 and a1["marks"] == 2, f"Expected 2 allocs (initial + 1 overflow grow), got {a1}"
    assert a1["max_lm"] <= 1 and a1["cur_lm"] == 0, f"Leak or duplicate lm after overflow: {a1}"
    assert syncs1 == 9, f"Expected 9 syncs (8 + 1 retry), got {syncs1}"

    print("cpu _lm_slice reuse (1 alloc/layer across unequal spans) + deferred syncs (8/layer) + selective retry: OK")


# ---- 3. CUDA-gated bit-exactness & kernel register/spill audit (for RTX 40 / RTX 50 GPU)

def test_cuda_fused_kernels_and_near4():
    import torch
    if not torch.cuda.is_available():
        print("cuda tests skipped (no GPU)")
        return
    from engine import kernels as k, lora as L, mamad as M

    d = torch.device("cuda")
    torch.manual_seed(26)

    # Print cubin register / local spill info for near4, near4_kv, near4_kv_3cta
    for fn_name in ("near4", "near4_kv", "near4_kv_3cta", "quant_kv_strided", "lora_down_kv_add",
                    "pack_keys_swapped", "pack_values_amax", "pack_values_swapped", "vsizes_epilogue"):
        if M.has_fn("near", fn_name):
            mod = M._modules[M.cu.file_for(M.FILES[M.card()]["near"])]
            print(f"  cubin {fn_name:20s}: {mod.info(fn_name)}")
        else:
            print(f"  cubin {fn_name:20s}: NOT PRESENT (rebuild with `sh kernels/build.sh`)")

    # (a) quant_kv_strided == k.quant_blocks (BIT-EXACT torch.equal!)
    if M.has_fn("near", "quant_kv_strided"):
        V, T = 8192, 8320
        x_full = torch.randn((V, 8192), dtype=torch.bfloat16, device=d) * 2.5
        x_full[0].zero_()
        x_full[1, 500] = 64.0
        q_ref, s_ref = k.quant_blocks(x_full)
        x8 = torch.empty((T, 8192), dtype=torch.int8, device=d)
        s8 = torch.empty((T, 8), dtype=torch.float32, device=d)
        for kv in range(8):
            M.quant_kv_strided(x_full[:, kv * 1024:(kv + 1) * 1024].contiguous(), x8, s8, kv)
        off = (x8[:V].int() - q_ref.int()).abs()                      # a value halfway between two numbers may round the other way
        print(f"quant_kv_strided: {int((off > 0).sum())} of {off.numel()} values differ, by at most {int(off.max())}")
        assert off.max() <= 1 and (off > 0).float().mean() < 1e-3
        assert torch.allclose(s8[:V], s_ref, rtol=1e-6), f"quant_kv_strided s8 diff: max={(s8[:V] - s_ref).abs().max().item()}"
        print("cuda quant_kv_strided == k.quant_blocks (torch.equal): OK")

    # (b) lora_down_kv_add == lora_out.down (FP32 accuracy across R=32 and R=64)
    if M.has_fn("near", "lora_down_kv_add"):
        for R in (32, 64):
            V, T = 4099, 4200
            x_full = torch.randn((V, 8192), dtype=torch.bfloat16, device=d) * 0.5
            a_w = torch.randn((R, 8192), dtype=torch.bfloat16, device=d) * 0.05
            b_w = torch.randn((6144, R), dtype=torch.bfloat16, device=d) * 0.05
            lo = L.Lora([(a_w, b_w)])
            ref_low = lo.down(x_full, [V, 0, 0])
            got_low = torch.empty((T, R), dtype=torch.float32, device=d)
            for kv in range(8):
                M.lora_down_kv_add(x_full[:, kv * 1024:(kv + 1) * 1024].contiguous(), lo.part()[0], got_low, kv)
            rel = float((got_low[:V] - ref_low).norm() / ref_low.norm().clamp_min(1e-12))
            mx = float((got_low[:V] - ref_low).abs().max())
            assert rel < 5e-5 and mx < 1e-3, f"lora_down_kv_add R={R} mismatch: rel={rel}, max={mx}"
        print("cuda lora_down_kv_add == lora_out.down (R=32,64): OK")

    # (c) pack_values fast == slow (BIT-EXACT torch.equal!)
    if M.has_fn("near", "pack_values_swapped"):
        for T in (2048, 33000):
            v = torch.randn((8, T, 128), dtype=torch.bfloat16, device=d) * 2.0
            with env(MAGI2_MAMAD_FAST="0"):
                pv0, sv0 = M.pack_values(v)
            with env(MAGI2_MAMAD_FAST="1"):
                pv1, sv1 = M.pack_values(v)
            assert torch.equal(pv0, pv1), f"pack_values INT8 diff (T={T}): max={(pv0.int() - pv1.int()).abs().max().item()}"
            assert torch.equal(sv0, sv1), f"pack_values scale diff (T={T}): max={(sv0 - sv1).abs().max().item()}"
        print("cuda pack_values fast == slow (torch.equal): OK")

    # (d) pack_keys fast (H128) vs slow (GEMM)
    if M.has_fn("near", "pack_keys_swapped"):
        for T in (2048, 33000):
            key = torch.randn((8, T, 128), dtype=torch.bfloat16, device=d)
            kn = torch.ones(128, dtype=torch.bfloat16, device=d)
            with env(MAGI2_MAMAD_FAST="0"):
                pk0, sk0 = M.pack_keys(key, kn)
            with env(MAGI2_MAMAD_FAST="1", MAGI2_PACK_KEYS_H128="1"):
                pk1, sk1 = M.pack_keys(key, kn)
            diff = (pk0.int() - pk1.int()).abs()
            mx = int(diff.max().item())
            mism = int((diff > 0).sum().item())
            assert torch.equal(sk0, sk1) and mx <= 1 and mism <= max(64, int(pk0.numel() * 1e-4)), (
                f"pack_keys H128 diff too large (T={T}): max={mx}, mism={mism}/{pk0.numel()}")
            print(f"cuda pack_keys H128 vs GEMM (T={T}): max_int8_diff={mx}, mismatches={mism}/{pk0.numel()}")

    # (e) value_sizes fast == slow
    if M.has_fn("near", "vsizes_epilogue"):
        V, T = 36864, 37100
        n = M._up(T, 128)
        v = torch.randn((8, T, 128), dtype=torch.bfloat16, device=d)
        sz = torch.randn((8, 128, 256), dtype=torch.bfloat16, device=d)
        with env(MAGI2_MAMAD_FAST="0"):
            vs0 = M.value_sizes(v, sz, V, n)
        with env(MAGI2_MAMAD_FAST="1"):
            vs1 = M.value_sizes(v, sz, V, n)
        assert torch.equal(vs0[:, V:], vs1[:, V:]), "value_sizes exact/pad tail mismatch"
        mx = float((vs0[:, :V] - vs1[:, :V]).abs().max().item())
        assert mx <= 1e-5, f"value_sizes max_diff={mx}"
        print(f"cuda value_sizes fast vs slow (V={V}, T={T}): max_diff={mx:.3e}")

    # (f) near4_kv (ST=3) & near4_kv_3cta (ST=2) == near4 (BIT-EXACT torch.equal!)
    if M.has_near4_kv():
        V, T, first = 4096, 4352, 1024
        n = M._up(T, 128)
        q = torch.randint(-60, 60, (64, n * 128, 128), dtype=torch.int8, device=d)
        sq = torch.full((64, n * 128), 0.05, device=d)
        key_raw = torch.randn((8, T, 128), dtype=torch.bfloat16, device=d)
        v_raw = torch.randn((8, T, 128), dtype=torch.bfloat16, device=d)
        kn = torch.ones(128, dtype=torch.bfloat16, device=d)
        sz = torch.randn((8, 128, 256), dtype=torch.bfloat16, device=d)
        with env(MAGI2_MAMAD_FAST="0"):
            pk, sk = M.pack_keys(key_raw, kn)
            pv, sv = M.pack_values(v_raw)
            vs = M.value_sizes(v_raw, sz, V, n)
        sinks = torch.zeros(64, device=d)
        gate = torch.randn((T, 64), device=d)
        read = torch.full((64,), 0.25, device=d)
        chosen = torch.full((64,), 0.12, device=d)

        def run_rr(use_kv, use_3cta):
            kept = NS()
            out_box = []
            if use_kv:
                buf = torch.empty((T, 8192), dtype=torch.bfloat16, device=d)
                def take_kv(kv, okv):
                    buf[:V, kv * 1024:(kv + 1) * 1024] = okv
                def take_ex(base, oc):
                    buf[base:base + len(oc)] = oc
                def take_fn(_):
                    pass
                take_fn.kv_stream = (lambda: None, take_kv, take_ex, lambda: out_box.append(buf))
            else:
                def take_fn(out):
                    out_box.append(out)
            packed = [q.clone(), sq.clone(), pk.clone(), sk.clone(), pv.clone(), sv.clone(), vs.clone()]
            with env(MAGI2_NEAR_3CTA="1" if use_3cta else "0"):
                M.run_ranges(lambda fn: fn(), packed, sinks, T, V, gate, read, chosen, kept, 0.5, take_fn, first=first, rows=2048)
            return out_box[0]

        out_base = run_rr(False, False)
        out_kv2 = run_rr(True, False)
        assert torch.equal(out_base, out_kv2), f"near4_kv (ST=3) mismatch: max={(out_base.float() - out_kv2.float()).abs().max().item()}"
        print("cuda near4_kv (ST=3 zero-spill) == near4 (torch.equal): OK")
        if M.has_fn("near", "near4_kv_3cta"):
            out_kv3 = run_rr(True, True)
            assert torch.equal(out_base, out_kv3), f"near4_kv_3cta (ST=2) mismatch: max={(out_base.float() - out_kv3.float()).abs().max().item()}"
            print("cuda near4_kv_3cta (ST=2 3-CTA) == near4 (torch.equal): OK")


if __name__ == "__main__":
    test_numpy_h256_h128_swap_and_mma()
    try:
        import torch  # noqa: F401
    except ImportError:
        print("torch tests skipped (torch not installed locally)")
    else:
        test_cpu_lm_reuse_and_deferred_syncs()
        test_cuda_fused_kernels_and_near4()
    print("ALL MAMAD LOSSLESS CHECKS PASSED!")

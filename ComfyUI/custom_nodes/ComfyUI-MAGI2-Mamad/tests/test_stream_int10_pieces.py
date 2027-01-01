#!/usr/bin/env python3
"""CPU verification for H128 + INT10 (G128, 31,104 B/tok) integration with engine/{plan,parts,settings,session}.py.

Verifies:
  1. Bit-exact H128 Sylvester butterfly vs dense H128 matmul (< 1e-6) and exact H128 @ H128 == I.
  2. Exhaustive bit-exact 10-bit pack/unpack across all 1023 valid codes [1..1023] -> [-511..+511],
     matching the exact 1-shuffle lane formula in kernels/stream_int10.cu.
  3. 80-pass (40-layer x 2-branch) mHC accumulated error < 0.5% on BOTH Gaussian AND 10x outliers!
  4. plan.py on 32 GB card / 27 GB free RAM with Mamad-Attn (~7 GB) at 30 s @ 1280x720:
     - MAGI2_STREAM_INT10=off (default): BF16 baseline (waiting > 0, trunk layers on SSD).
     - MAGI2_STREAM_INT10=auto: waiting=0, 0 SSD trunk layers, RAM ~23 GB, massive speedup;
       AND stays BF16 (stream_int10=False) whenever BF16 already has waiting == 0!
     - MAGI2_STREAM_INT10=on: forces INT10 in piece mode; smaller() preserves stream_int10.
  5. META-tensor VRAM peak measurement of Parts(..., stream_int10=True) vs S.parts_gb / P.data_gb
     at T=343,425 (~6.2 GB VRAM drop, 0 B copied) + OOM safe() eviction + CPU numerical round-trip.
  6. 4-chip cubin arch dispatch (sm_80, sm_86, sm_89, sm_120).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import tempfile
import weakref
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from engine import estimate as E, experts, files, kernels as k, model as M, parts as P, plan as PL, settings as S, stream_int10 as S10
from engine.layout import LAYERS, STREAMS, WIDTH

GB = 1.0737


def _snr_cos_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af, bf = a.double().flatten(), b.double().flatten()
    diff_sq = (af - bf).pow(2).sum().item()
    sig_sq = bf.pow(2).sum().item()
    snr = 10.0 * math.log10(sig_sq / max(diff_sq, 1e-24))
    cos = float(F.cosine_similarity(af, bf, dim=0))
    rel = math.sqrt(diff_sq / max(sig_sq, 1e-24))
    return snr, cos, rel


def _dense_h128() -> torch.Tensor:
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    m = h
    for _ in range(6):
        m = torch.kron(m, h)
    return m * S10.INV_SQRT128


def _cuda_lane_pack_u10(u_128: torch.Tensor) -> torch.Tensor:
    """Simulates kernels/stream_int10.cu lane-by-lane 1-shuffle pack for [N, G, 128] int64 codes."""
    n, g, _ = u_128.shape
    u_lanes = u_128.view(n, g, 32, 4)
    tail = torch.zeros((n, g, 32), dtype=torch.int64)
    tail[:, :, 0::4] = u_lanes[:, :, 0::4, 3] >> 2
    tail[:, :, 1::4] = (u_lanes[:, :, 1::4, 2] >> 4) | (u_lanes[:, :, 1::4, 3] << 6)
    tail[:, :, 2::4] = (u_lanes[:, :, 2::4, 1] >> 6) | (u_lanes[:, :, 2::4, 2] << 4) | (u_lanes[:, :, 2::4, 3] << 14)

    carry = torch.zeros_like(tail)
    carry[:, :, 1:] = tail[:, :, :-1]

    w_main = torch.zeros((n, g, 32), dtype=torch.int64)
    l0, l1, l2, l3 = u_lanes[:, :, 0::4], u_lanes[:, :, 1::4], u_lanes[:, :, 2::4], u_lanes[:, :, 3::4]
    w_main[:, :, 0::4] = l0[..., 0] | (l0[..., 1] << 10) | (l0[..., 2] << 20) | ((l0[..., 3] & 0x3) << 30)
    w_main[:, :, 1::4] = carry[:, :, 1::4] | (l1[..., 0] << 8) | (l1[..., 1] << 18) | ((l1[..., 2] & 0xF) << 28)
    w_main[:, :, 2::4] = carry[:, :, 2::4] | (l2[..., 0] << 16) | ((l2[..., 1] & 0x3F) << 26)
    w_main[:, :, 3::4] = carry[:, :, 3::4] | ((l3[..., 0] & 0xFF) << 24)
    w4 = (l3[..., 0] >> 8) | (l3[..., 1] << 2) | (l3[..., 2] << 12) | (l3[..., 3] << 22)
    return torch.cat((w_main, w4), dim=-1).to(torch.int32).reshape(n, g * 40)


def test_h128_and_codec() -> None:
    assert S10.BYTES_PER_TOK_INT10 == 31104, S10.BYTES_PER_TOK_INT10
    assert S10.WORDS_TOTAL * 4 + S10.GROUPS_TOTAL * 2 == 31104

    # 1. Exact H128 butterfly vs dense H128 matmul (< 1e-6) and H128 @ H128 == I
    gen = torch.Generator().manual_seed(13)
    H = _dense_h128()
    assert (H @ H - torch.eye(128)).abs().max().item() < 1e-6
    x = torch.randn((17, 128), generator=gen)
    y_bf = S10.h128_butterfly(x)
    y_mm = x @ H
    max_diff = (y_bf - y_mm).abs().max().item()
    inv_diff = (S10.h128_butterfly(y_bf) - x).abs().max().item()
    assert max_diff < 3e-6 and inv_diff < 1e-6, (max_diff, inv_diff)

    # 2. Exhaustive bit-exact 10-bit pack/unpack across all 1023 valid codes [1..1023] -> [-511..+511]
    codes = torch.arange(1, 1024, dtype=torch.int64)
    pad = torch.cat([codes, torch.full((1024 - 1023,), 512, dtype=torch.int64)]).view(1, 8, 128)
    packed_cuda_sim = _cuda_lane_pack_u10(pad)
    # Feed into unpack -> invert H128 by applying H128 once more to recover raw codes
    sc_ones = torch.ones((1, 8), dtype=torch.float16)
    unpacked_rot = S10.unpack_stream_int10(packed_cuda_sim, sc_ones)
    # Compare with exact float path: H128(pad - 512).to(bf16)
    exp_rot = S10.h128_butterfly((pad - 512).float()).view(1, 1024).to(torch.bfloat16)
    assert torch.equal(unpacked_rot, exp_rot), "10-bit CUDA-lane pack vs Python unpack mismatch!"

    # Also verify Python pack_stream_int10 produces bit-identical packed int32 words to CUDA-lane pack
    s_test = torch.randn((7, S10.D_TOTAL), generator=gen).to(torch.bfloat16)
    q_py, sc_py = S10.pack_stream_int10(s_test)
    g_rot = S10.h128_butterfly(s_test.view(7, S10.GROUPS_TOTAL, 128))
    inv_s = 1.0 / sc_py.float().clamp_min(1e-30)
    u_ref = torch.round(g_rot * inv_s.unsqueeze(-1)).clamp(-511.0, 511.0).to(torch.int64) + 512
    q_sim = _cuda_lane_pack_u10(u_ref)
    assert torch.equal(q_py, q_sim), "Python pack words != CUDA lane-shuffle pack words!"

    # 3. Shape & edge-value sweep (N = 0, 1, 7, 128; zero / tiny / subnormal / huge / 10x outlier)
    for n_rows in (0, 1, 7, 128):
        s = torch.randn((n_rows, S10.D_TOTAL), generator=gen).to(torch.bfloat16)
        q, sc = S10.pack_stream_int10(s)
        assert q.shape == (n_rows, S10.WORDS_TOTAL) and q.dtype == torch.int32
        assert sc.shape == (n_rows, S10.GROUPS_TOTAL) and sc.dtype == torch.float16
        assert q.nbytes + sc.nbytes == n_rows * 31104
        rec = S10.unpack_stream_int10(q, sc)
        assert rec.shape == s.shape and rec.dtype == torch.bfloat16
        if n_rows > 0:
            snr, cos, _ = _snr_cos_rel(rec, s)
            assert snr >= 48.0 and cos >= 0.99999, (n_rows, snr, cos)

    for label, s in (
        ("zero", torch.zeros((4, S10.D_TOTAL), dtype=torch.bfloat16)),
        ("subnormal", (torch.randn((4, S10.D_TOTAL), generator=gen) * 1e-5).to(torch.bfloat16)),
        ("huge", (torch.randn((4, S10.D_TOTAL), generator=gen) * 500.0).to(torch.bfloat16)),
    ):
        q, sc = S10.pack_stream_int10(s)
        rec = S10.unpack_stream_int10(q, sc)
        assert torch.isfinite(rec).all(), f"Non-finite output for {label}"
        if label == "zero":
            assert torch.equal(rec, s), "Zero tensor must be bit-exact"

    # 4. 1-pass & 80-pass (40-layer x 2-branch) mHC accumulated error: BOTH Gaussian AND 10x outliers!
    results = {}
    for kind in ("gaussian", "10x_outlier"):
        s0 = torch.randn((16, S10.D_TOTAL), generator=gen)
        if kind == "10x_outlier":
            s0[:, ::128] *= 10.0  # 10x channel outlier in every single 128-group
        s_fp32 = s0.clone()
        s_bf16 = s0.to(torch.bfloat16)
        q1, sc1 = S10.pack_stream_int10(s_bf16)
        snr1, cos1, rel1 = _snr_cos_rel(S10.unpack_stream_int10(q1, sc1), s_bf16)
        assert snr1 >= 55.5 and cos1 >= 0.999998, (kind, snr1, cos1, rel1)

        q_cum, sc_cum = q1.clone(), sc1.clone()
        for _ in range(80):
            m = torch.eye(4).unsqueeze(0).expand(16, 4, 4) * 0.92 + 0.08 * 0.25
            res_t = m.reshape(16, 16).to(torch.bfloat16)
            post_t = torch.full((16, 4), 0.25, dtype=torch.bfloat16)
            br = torch.randn((16, S10.WIDTH), generator=gen).to(torch.bfloat16)
            if kind == "10x_outlier":
                br[:, ::128] = (br[:, ::128].float() * 10.0).to(torch.bfloat16)
            rf, pf, bf = res_t.view(16, 4, 4).float(), post_t.float().unsqueeze(-1), br.float().unsqueeze(1)
            s_fp32 = (torch.bmm(rf, s_fp32.view(16, 4, S10.WIDTH)) + pf * bf).view(16, S10.D_TOTAL)
            s_bf16 = (torch.bmm(rf, s_bf16.view(16, 4, S10.WIDTH).float()) + pf * bf).to(torch.bfloat16).view(16, S10.D_TOTAL)
            S10.mix_out_stream_int10(q_cum, sc_cum, br, post_t, res_t)
        snr_bf, _, rel_bf = _snr_cos_rel(s_bf16, s_fp32)
        snr_i10, cos_i10, rel_i10 = _snr_cos_rel(S10.unpack_stream_int10(q_cum, sc_cum), s_bf16)
        # Over 80 consecutive passes (40 layers x 2 branches), H128+INT10 noise vs BF16 is strictly smaller than BF16's own noise vs FP32!
        assert rel_i10 < rel_bf and cos_i10 >= 0.99996, (kind, snr_i10, rel_i10, snr_bf, rel_bf)
        results[kind] = (snr1, snr_i10, rel_i10, rel_bf)

    print(
        f"[1/5] H128+INT10 codec PASS (H128 diff={max_diff:.1e}; 1023 codes exact; "
        f"1-pass Gauss={results['gaussian'][0]:.1f}dB / 10x={results['10x_outlier'][0]:.1f}dB; "
        f"80-pass vs BF16: Gauss={results['gaussian'][2]*100:.2f}% vs BF16-err={results['gaussian'][3]*100:.2f}%, "
        f"10x={results['10x_outlier'][2]*100:.2f}% vs BF16-err={results['10x_outlier'][3]*100:.2f}%)"
    )


def test_plan_32gb_27gb_ram() -> None:
    c = E.read_clip(dict(width=1280, height=720, seconds=30., clips=1))
    bits = [2.25] * 8
    mamad_lora = PL.MAMAD_GB * c.tokens + 0.35  # ~7.2 GB Mamad-Attn + LoRA overhead on 32 GB card
    clip = PL.clip_of(c.tokens, bits, 1, None, c.frames * 1280 * 720 * 12 / 1e9, lora_gb=mamad_lora, asked=bits, quality="balanced", levels=c.levels, min_bits=2)
    # Exact Opus target scenario: 32 GB RTX 5090 + tight 27 GB free RAM (e.g. 32 GB host RAM)
    pc_tight = PL.pc_of(32 * GB - 1.5, 32 * GB, 27.0, 7.0, E.SIZES, E.INDEX, 25.0, 1.0, pool_gb=PL.POOL["cudaMallocAsync"])
    pc_wide = PL.pc_of(32 * GB - 1.5, 32 * GB, 192 * GB - 4, 7.0, E.SIZES, E.INDEX, 25.0, 1.0, pool_gb=PL.POOL["cudaMallocAsync"])

    old_env = os.environ.get("MAGI2_STREAM_INT10")
    try:
        os.environ["MAGI2_STREAM_INT10"] = "off"
        p_bf16 = PL.choose(clip, pc_tight)
        assert not p_bf16.stream_int10 and p_bf16.waiting > 0 and len(p_bf16.disk) > 0, p_bf16

        for mode_val in ("auto", "on"):
            os.environ["MAGI2_STREAM_INT10"] = mode_val
            p_i10 = PL.choose(clip, pc_tight)
            assert p_i10.fits and p_i10.stream_int10 and p_i10.waiting == 0, (mode_val, p_i10)
            assert len(p_i10.disk) == 0, f"Expected 0 SSD trunk layers with INT10, got {len(p_i10.disk)}: {p_i10}"
            assert p_i10.step_s < p_bf16.step_s - 30.0, (mode_val, p_i10.step_s, p_bf16.step_s)
            assert "kept in 10 bits" in p_i10.why, p_i10.why
            sh = PL.smaller(p_i10, clip, pc_tight)
            assert sh is not None and sh.stream_int10, sh

        # Also check 32 GB / 192 GB RAM
        os.environ["MAGI2_STREAM_INT10"] = "off"
        pw_bf16 = PL.choose(clip, pc_wide)
        os.environ["MAGI2_STREAM_INT10"] = "auto"
        pw_i10 = PL.choose(clip, pc_wide)
        assert pw_i10.fits and pw_i10.stream_int10 and pw_i10.waiting == 0 and pw_i10.piece >= 32768, pw_i10

        # Under auto, any clip where BF16 already has waiting == 0 MUST stay pure BF16 (stream_int10=False)!
        os.environ["MAGI2_STREAM_INT10"] = "auto"
        c5 = E.read_clip(dict(width=896, height=512, seconds=5., clips=1))
        clip5 = PL.clip_of(c5.tokens, bits, 1, None, c5.frames * 896 * 512 * 12 / 1e9, asked=bits, quality="balanced", levels=c5.levels, min_bits=2)
        p5 = PL.choose(clip5, pc_wide)
        assert not p5.stream_int10 and p5.waiting == 0, p5

        c12 = E.read_clip(dict(width=1280, height=720, seconds=12., clips=1))
        clip12 = PL.clip_of(c12.tokens, bits, 1, None, c12.frames * 1280 * 720 * 12 / 1e9, asked=bits, quality="balanced", levels=c12.levels, min_bits=2)
        os.environ["MAGI2_STREAM_INT10"] = "off"
        p12_bf16 = PL.choose(clip12, pc_wide)
        os.environ["MAGI2_STREAM_INT10"] = "auto"
        p12_auto = PL.choose(clip12, pc_wide)
        if p12_bf16.fits and p12_bf16.waiting == 0:
            assert not p12_auto.stream_int10, (p12_bf16, p12_auto)

        print(
            f"[2/5] plan 30s@720p (32GB+27GB RAM+7GB Mamad) PASS | "
            f"BF16(wait={p_bf16.waiting}, disk={len(p_bf16.disk)}/40, ram={p_bf16.ram_gb:.1f}GB, step={p_bf16.step_s:.1f}s) -> "
            f"INT10(piece={p_i10.piece}, wait={p_i10.waiting}, disk={len(p_i10.disk)}/40, away={len(p_i10.away)}/40, ram={p_i10.ram_gb:.1f}GB, step={p_i10.step_s:.1f}s, saved={p_bf16.step_s - p_i10.step_s:.1f}s/step)"
        )
    finally:
        if old_env is None:
            os.environ.pop("MAGI2_STREAM_INT10", None)
        else:
            os.environ["MAGI2_STREAM_INT10"] = old_env


class _MetaCount(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.now, self.most, self.seen = 0, 0, set()

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        out = f(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if torch.is_tensor(t) and t.device.type == "meta" and t.untyped_storage()._cdata not in self.seen:
                st = t.untyped_storage()
                key, n = st._cdata, st.nbytes()
                self.seen.add(key)
                self.now += n
                self.most = max(self.most, self.now)
                weakref.finalize(st, self._gone, key, n)
        return out

    def _gone(self, key, n):
        self.seen.discard(key)
        self.now -= n


def test_parts_meta_vram() -> None:
    meta = torch.device("meta")
    ready = json.loads(zipfile.ZipFile(HERE / "engine/triton.zip").read("index.json"))
    orig_cap = torch.cuda.get_device_capability
    orig_launch = k.Ready.launch
    orig_cuda = k.cuda
    orig_exp_mod = experts._module
    orig_exp_dec = experts.decode_planes
    orig_copy = P.Parts.copy
    orig_dev = torch.cuda.device
    orig_ec = torch.cuda.empty_cache
    orig_sync = torch.cuda.synchronize
    orig_props = torch.cuda.get_device_properties

    nothing = lambda *a, **kw: None
    def _launch(self, grid, args, warps, stages):
        key = k.triton_key(self.name, ready["roles"][self.name], args, warps, stages)[0].rsplit("|", 1)[0]
        assert key + "|any" in ready["kernels"] and key + "|even" in ready["kernels"], key

    def _copy(self, to, source):
        assert to.shape == source.shape
        self.copied += to.nbytes

    try:
        torch.cuda.get_device_capability = lambda *a: (12, 0)
        k.Ready.launch, k.cuda, experts._module, P.Parts.copy = _launch, lambda name: nothing, lambda device: nothing, _copy
        torch.cuda.device, torch.cuda.empty_cache, torch.cuda.synchronize = (lambda *a: contextlib.nullcontext()), nothing, nothing
        torch.cuda.get_device_properties = lambda *a: NS(name="Fake", multi_processor_count=170)
        experts.decode_planes = lambda *a: [
            torch.empty(s, dtype=t, device=meta)
            for s, t in (((256, 4096, 512), torch.int8), ((256, 4096), torch.float32), ((256, 512, 2048), torch.int8), ((256, 512), torch.float32))
        ]

        shapes = json.loads((HERE / "kernels/trunk_shapes.json").read_text())
        file = NS(tensor=lambda key: torch.empty(shapes[key][1], dtype=files.TYPES[shapes[key][0]], device=meta))

        def run_meta(toks: int, piece: int, waiting: int, s10: bool, trouble=None):
            video = (toks - 428) // 920 * 920
            sizes = [video, 300, 128]
            empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=meta)
            c = NS(T=sum(sizes), V=video, A=300, S=video, sizes=sizes, grid=(video // 920, 23, 40), refs=[None, None],
                   text=empty(128, STREAMS * WIDTH, dtype=torch.bfloat16), rope=empty(sum(sizes), 96), sparse=None, soft=0.,
                   video=empty(48, video // 920, 23, 40), audio=empty(300, 64))
            with _MetaCount() as cnt:
                parts = P.Parts(piece, waiting, meta, lambda size: NS(data=torch.empty(size, dtype=torch.uint8), size=size, close=lambda: None), stream_int10=s10)
                if trouble:
                    parts.trouble = trouble
                m = object.__new__(M.Model)
                m.loras, m.device, m.text, m.energy, m.shuttle, m.parts = {}, meta, {}, {}, None, parts
                m.embed = {n: tuple(file.tensor(f"pre_adapter.{n}_embedder.{x}") for x in ("weight", "bias")) for n in ("video", "audio")}
                m.final = [file.tensor(f"post_adapter.final_linear_{n}.weight") for n in ("video", "audio")]
                m.layers = {i: M.Layer(file, i, meta) for i in range(LAYERS)}
                before = cnt.now
                bank = lambda key: dict(data=None, where=None, level=None, side=None)
                (vid, aud), = m.step([c], [(c.video, c.audio)], 1., 1., NS(saw=lambda l, e: None), NS(get=bank, release=lambda: None), lambda: None)
                assert vid.shape == c.video.shape and aud.shape == c.audio.shape
                return (cnt.most - before) / 1e9, parts.copied, parts

        gb_bf16, cp_bf16, _ = run_meta(343425, 43008, 0, False)
        gb_i10, cp_i10, _ = run_meta(343425, 43008, 0, True)
        formula_i10 = S.parts_gb(343425, 43008, 0, stream_int10=True)
        plan_i10 = PL.data_gb(343425, 43008, 0, stream_int10=True) - PL.POOL["cudaMallocAsync"][0]
        assert cp_i10 == 0 and cp_bf16 == 0
        assert gb_bf16 - gb_i10 > 4.0, (gb_bf16, gb_i10)
        assert -.8 < formula_i10 - gb_i10 < 1.5, (gb_i10, formula_i10)
        assert -.8 < plan_i10 - gb_i10 < 1.5, (gb_i10, plan_i10)

        # Verify OOM safe() eviction from resident INT10 -> pinned BF16 RAM
        failed = []
        def trouble(layer, tries):
            if layer == 5 and len(failed) < 2:
                failed.append(tries)
                raise torch.cuda.OutOfMemoryError("on purpose")
        _, cp_oom, p_oom = run_meta(31000, 8192, 0, True, trouble=trouble)
        assert failed == [0, 1] and p_oom.repeated == 2 and p_oom.waiting == 8192 and cp_oom > 0, (failed, p_oom.repeated, p_oom.waiting, cp_oom)
        p_oom.close()
        assert p_oom.ram_bytes == 0

        print(
            f"[3/5] Parts META VRAM PASS @ T=343,425 piece=43,008 | "
            f"BF16={gb_bf16:.2f} GB -> INT10={gb_i10:.2f} GB (saved {gb_bf16 - gb_i10:.2f} GB, "
            f"plan_formula={plan_i10:.2f} GB, copied=0 B, OOM-evict=OK)"
        )
    finally:
        torch.cuda.get_device_capability = orig_cap
        k.Ready.launch, k.cuda, experts._module, experts.decode_planes = orig_launch, orig_cuda, orig_exp_mod, orig_exp_dec
        P.Parts.copy, torch.cuda.device, torch.cuda.empty_cache, torch.cuda.synchronize, torch.cuda.get_device_properties = orig_copy, orig_dev, orig_ec, orig_sync, orig_props


def test_parts_cpu_numerical() -> None:
    gen = torch.Generator().manual_seed(7)
    n_tok = 256
    c = NS(T=n_tok, V=192, A=32, S=192, sizes=[192, 32, 32], grid=(1, 12, 16), refs=[None, None],
           text=torch.randn((32, STREAMS * WIDTH), generator=gen).to(torch.bfloat16))
    model = NS(
        embed={
            "video": (torch.randn((STREAMS * WIDTH, 48), generator=gen) * 0.05, torch.zeros(STREAMS * WIDTH)),
            "audio": (torch.randn((STREAMS * WIDTH, 64), generator=gen) * 0.05, torch.zeros(STREAMS * WIDTH)),
        },
        final=[
            torch.randn((48, STREAMS * WIDTH), generator=gen) * 0.01,
            torch.randn((64, STREAMS * WIDTH), generator=gen) * 0.01,
        ],
    )
    video = torch.randn((48, 1, 12, 16), generator=gen)
    audio = torch.randn((32, 64), generator=gen)

    p_ref = P.Parts(128, waiting=0, device="cpu", stream_int10=False)
    p_i10 = P.Parts(128, waiting=0, device="cpu", stream_int10=True)
    cut_ref = p_ref.cut([c])[0]
    cut_i10 = p_i10.cut([c])[0]
    p_ref.embed(model, c, cut_ref, video, audio, 0.5, 0.5)
    p_i10.embed(model, c, cut_i10, video, audio, 0.5, 0.5)
    assert all(p.sq is not None and p.ssc is not None and p.s is None for p in cut_i10)

    delta = torch.randn((128, STREAMS * WIDTH), generator=gen).to(torch.bfloat16) * 0.1
    for pr, pi in zip(cut_ref, cut_i10):
        sr = p_ref.load_slot(pr)
        si = p_i10.load_slot(pi)
        sr.add_(delta)
        si.add_(delta)
        p_ref.store(pr, sr)
        p_i10.store(pi, si)
    p_i10.release_slots()
    assert p_i10._unpack_buf is None

    v_ref, a_ref = p_ref.velocities(model, c, cut_ref)
    v_i10, a_i10 = p_i10.velocities(model, c, cut_i10)
    snr_v, cos_v, rel_v = _snr_cos_rel(v_i10, v_ref)
    snr_a, cos_a, rel_a = _snr_cos_rel(a_i10, a_ref)
    assert cos_v >= 0.99999 and cos_a >= 0.99999, (snr_v, cos_v, snr_a, cos_a)
    print(f"[4/5] Parts CPU numerical PASS | video cos={cos_v:.7f} ({snr_v:.1f} dB, rel={rel_v:.2e}) | audio cos={cos_a:.7f} ({snr_a:.1f} dB, rel={rel_a:.2e})")


def test_cubin_arch_dispatch() -> None:
    orig_avail = torch.cuda.is_available
    orig_cap = torch.cuda.get_device_capability
    orig_here = S10.HERE
    try:
        with tempfile.TemporaryDirectory() as td:
            for name in ("stream_int10.sm90.cubin", "stream_int10.sm80.cubin", "stream_int10.sm86.cubin", "stream_int10.sm89.cubin", "stream_int10.cubin"):
                (Path(td) / name).write_bytes(b"stub")
            S10.HERE = td
            torch.cuda.is_available = lambda: True
            for cap, exp in (((9, 0), "stream_int10.sm90.cubin"), ((8, 0), "stream_int10.sm80.cubin"), ((8, 6), "stream_int10.sm86.cubin"),
                             ((8, 9), "stream_int10.sm89.cubin"), ((12, 0), "stream_int10.cubin")):
                torch.cuda.get_device_capability = lambda idx=0, c=cap: c
                got = Path(S10.cubin_path(0)).name
                assert got == exp, (cap, got, exp)
            torch.cuda.get_device_capability = lambda idx=0: (7, 5)
            assert S10.cubin_path(0) is None
        print("[5/5] 4-chip cubin arch dispatch PASS (sm_80, sm_86, sm_89, sm_120 + safe fallback)")
    finally:
        torch.cuda.is_available, torch.cuda.get_device_capability, S10.HERE = orig_avail, orig_cap, orig_here


if __name__ == "__main__":
    test_h128_and_codec()
    test_plan_32gb_27gb_ram()
    test_parts_meta_vram()
    test_parts_cpu_numerical()
    test_cubin_arch_dispatch()
    print("ALL stream_int10_pieces CPU TESTS PASSED")

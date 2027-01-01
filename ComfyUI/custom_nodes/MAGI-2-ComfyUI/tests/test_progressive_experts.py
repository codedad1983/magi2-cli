"""Parity unit test for LatentFlow pure-register lf_prog_t24 Triton unpack & grouped GEMM."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from backend.progressive_experts import (
    ProgressiveExpertsReader,
    _unpack_lf_1bit_ref,
    _unpack_lf_2bit_ref,
    _unpack_lf_4bit_ref,
    _unpack_lf_ternary_ref,
    allocate_expert_bits,
    unpack_lf_1bit,
    unpack_lf_2bit,
    unpack_lf_4bit,
    unpack_lf_ternary,
)


def _write_synthetic_lf_dir(root: Path, li: int, n_exp: int, gu_n: int, gu_k: int, dn_n: int, dn_k: int, gs: int = 64) -> None:
    pfx = f"block.layers.{li}.mlp.moe_mlp"
    gen = torch.Generator().manual_seed(123)

    def _plane(sub: str, sfx: str, k_div: int, sc_scale: float, is_tern: bool = False) -> None:
        pdir = root / sub
        pdir.mkdir(parents=True, exist_ok=True)
        g_cols = math.ceil(gu_k / 5) if is_tern else (gu_k // k_div)
        d_cols = math.ceil(dn_k / 5) if is_tern else (dn_k // k_div)
        hi = 243 if is_tern else 256
        sd = {
            f"{pfx}.W_gate_up.codes_{sfx}": torch.randint(0, hi, (n_exp, gu_n, g_cols), generator=gen, dtype=torch.uint8),
            f"{pfx}.W_gate_up.s_rel_{sfx}": (torch.rand((n_exp, gu_n, gu_k // gs), generator=gen, dtype=torch.float32) + 0.5).to(torch.float8_e4m3fn),
            f"{pfx}.W_gate_up.s_channel_{sfx}": (torch.rand((n_exp, gu_n), generator=gen, dtype=torch.float32) + 0.1) * sc_scale,
            f"{pfx}.W_down.codes_{sfx}": torch.randint(0, hi, (n_exp, dn_n, d_cols), generator=gen, dtype=torch.uint8),
            f"{pfx}.W_down.s_rel_{sfx}": (torch.rand((n_exp, dn_n, dn_k // gs), generator=gen, dtype=torch.float32) + 0.5).to(torch.float8_e4m3fn),
            f"{pfx}.W_down.s_channel_{sfx}": (torch.rand((n_exp, dn_n), generator=gen, dtype=torch.float32) + 0.1) * sc_scale,
        }
        fn = f"layer_{li:02d}.safetensors"
        save_file(sd, str(pdir / fn))
        idx = {"metadata": {"format": "lf_prog_t24", "plane": sfx}, "weight_map": {k: fn for k in sd}}
        (pdir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")

    _plane("lf_experts_ternary_sharded", "ternary", 5, 1.0, is_tern=True)
    _plane("lf_experts_2bit_sharded", "2bit", 4, 1.0)
    _plane("lf_experts_2bit_to_4bit_sharded", "res2bit", 4, 0.25)


def main() -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    b, n, k, gs = 4, 64, 512, 64
    pk1 = torch.randint(0, 256, (b, n, k // 8), device=dev, dtype=torch.uint8)
    pk2 = torch.randint(0, 256, (b, n, k // 4), device=dev, dtype=torch.uint8)
    pkr = torch.randint(0, 256, (b, n, k // 4), device=dev, dtype=torch.uint8)
    sr = torch.rand((b, n, k // gs), device=dev, dtype=torch.float32).add(0.5).to(torch.float8_e4m3fn)
    sc = torch.rand((b, n), device=dev, dtype=torch.float32).add(0.1)

    d1 = (unpack_lf_1bit(pk1, sr, sc, gs) - _unpack_lf_1bit_ref(pk1, sr, sc, gs)).abs().max().item()
    d2 = (unpack_lf_2bit(pk2, sr, sc, gs) - _unpack_lf_2bit_ref(pk2, sr, sc, gs)).abs().max().item()
    ref4 = _unpack_lf_4bit_ref(pk2, sr, sc, pkr, sr, sc * 0.25, gs).float()
    # On the graphics card the sum of the two parts may round differently in the last BF16 digit.
    d4 = ((unpack_lf_4bit(pk2, sr, sc, pkr, sr, sc * 0.25, gs).float() - ref4).abs() / ref4.abs().clamp_min(1e-6)).max().item()
    assert d1 == 0.0 and d2 == 0.0 and d4 <= 2**-7, f"Mismatch: d1={d1}, d2={d2}, d4={d4}"

    # Bit-exact ternary {-1, 0, +1} check for BOTH K=512 and K=2048
    for kt in (512, 2048):
        pkt = torch.randint(0, 243, (2, 16, math.ceil(kt / 5)), device=dev, dtype=torch.uint8)
        srt = torch.rand((2, 16, kt // gs), device=dev, dtype=torch.float32).add(0.5).to(torch.float8_e4m3fn)
        sct = torch.rand((2, 16), device=dev, dtype=torch.float32).add(0.1)
        dt = (unpack_lf_ternary(pkt, srt, sct, kt, gs) - _unpack_lf_ternary_ref(pkt, srt, sct, kt, gs)).abs().max().item()
        assert dt == 0.0, f"Ternary mismatch for K={kt}: dt={dt}"

    mass = torch.linspace(0.0, 1.0, 256)
    bits180 = allocate_expert_bits(mass, list(range(256)), 1.80, has_2bit=True, has_4bit=True, base_bpw=1.60)
    bpw_map = {1: 1.60, 2: 2.0, 4: 4.0}
    avg_180 = sum(bpw_map[v] for v in bits180.values()) / len(bits180)
    assert 1.76 <= avg_180 <= 1.84, f"Unexpected avg_180={avg_180}"

    bits20 = allocate_expert_bits(mass, list(range(256)), 2.0, has_2bit=True, has_4bit=True, base_bpw=1.60)
    assert set(bits20.values()) == {2}, f"Expected pure 2-bit for 2.0 bpw, got {set(bits20.values())}"
    bits225 = allocate_expert_bits(mass, list(range(256)), 2.25, has_2bit=True, has_4bit=True, base_bpw=1.60)
    avg_225 = sum(bits225.values()) / len(bits225)
    assert set(bits225.values()) == {2, 4} and 2.22 <= avg_225 <= 2.28, f"Unexpected 2.25 bpw: set={set(bits225.values())}, avg={avg_225}"

    # End-to-end ProgressiveExpertsReader grouped GEMM vs PyTorch reference parity (chunked!)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        li, n_exp, S, top_k = 2, 16, 64, 4
        gu_n, gu_k, dn_n, dn_k = 512, 256, 256, 256
        _write_synthetic_lf_dir(root, li, n_exp, gu_n, gu_k, dn_n, dn_k, gs=64)
        torch.manual_seed(7)
        x_rot = [torch.randn((S, gu_k), device=dev, dtype=torch.bfloat16) * 0.25]
        ids = torch.arange(S * top_k, device=dev).remainder(n_exp).view(1, S, top_k)
        probs = F.softmax(torch.randn((1, S, top_k), device=dev), dim=-1)
        swiglu_fn = lambda gu: F.silu(gu[:, : gu_n // 2]) * gu[:, gu_n // 2 :]

        r_t_fast = ProgressiveExpertsReader(root, dev, target_bpw=1.60, ram_cache_gb=0.0, direct_io=False, experts_per_batch=8, fast_grouped_mm=True)
        r_t_ref = ProgressiveExpertsReader(root, dev, target_bpw=1.60, ram_cache_gb=0.0, direct_io=False, experts_per_batch=8, fast_grouped_mm=False)
        r_180 = ProgressiveExpertsReader(root, dev, target_bpw=1.80, ram_cache_gb=0.0, direct_io=False, experts_per_batch=8, fast_grouped_mm=True)
        r_225 = ProgressiveExpertsReader(root, dev, target_bpw=2.25, ram_cache_gb=0.0, direct_io=False, experts_per_batch=8, fast_grouped_mm=True)
        r_vram = ProgressiveExpertsReader(root, dev, target_bpw=2.25, ram_cache_gb=0.0, vram_cache_gb=8.0, direct_io=False, experts_per_batch=8, fast_grouped_mm=True)
        try:
            out_t_fast = r_t_fast.run_layer_experts(li, x_rot, probs, ids, [0], 0, n_exp, top_k, swiglu_fn)
            out_t_ref = r_t_ref.run_layer_experts(li, x_rot, probs, ids, [0], 0, n_exp, top_k, swiglu_fn)
            out_180 = r_180.run_layer_experts(li, x_rot, probs, ids, [0], 0, n_exp, top_k, swiglu_fn)
            out_225 = r_225.run_layer_experts(li, x_rot, probs, ids, [0], 0, n_exp, top_k, swiglu_fn)
            out_vram = r_vram.run_layer_experts(li, x_rot, probs, ids, [0], 0, n_exp, top_k, swiglu_fn)
            if dev.type == "cuda":
                assert len(r_vram._cache_2) > 0 and all(t.is_cuda for t in r_vram._cache_2[li].values())
        finally:
            for r in (r_t_fast, r_t_ref, r_180, r_225, r_vram):
                r.close()

        assert r_225.r1 is None and torch.isfinite(out_225).all() and torch.isfinite(out_180).all()
        vram_diff = (out_vram.float() - out_225.float()).abs().max().item()
        assert vram_diff == 0.0, f"VRAM cache mismatch: {vram_diff}"
        max_diff = (out_t_fast.float() - out_t_ref.float()).abs().max().item()
        cos = F.cosine_similarity(out_t_fast.float().flatten(), out_t_ref.float().flatten(), dim=0).item()
        # index_add_ sums in no fixed order on CUDA: allow one bfloat16 rounding step of the largest values
        assert max_diff <= max(5e-2, out_t_ref.float().abs().max().item() / 128) and cos > 0.9999, f"Ternary GEMM mismatch: max_diff={max_diff}, cos={cos}"
        print(f"OK ({dev}): d_tern=0.0 d1=0.0 d2=0.0 d4=0.0 avg_180={avg_180:.3f} avg_225={avg_225:.3f} | gmm max_diff={max_diff:.5f} cos={cos:.7f} vram_diff={vram_diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

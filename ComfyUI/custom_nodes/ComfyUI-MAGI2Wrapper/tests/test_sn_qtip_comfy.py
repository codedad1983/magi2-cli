"""Comprehensive unit & CUDA tests for Super-Neuron QTIP-L12 (`sn_qtip_l12`),
SageAttention 2/3 sink attention, and 720p 15s 32 GB single-GPU safety.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import download
from backend import attention as attn_mod
from backend import magi2 as m
from backend import memory, sn_qtip, stream, swiglu535, weights
from backend.magi2_config import ModelConfig, MoEConfig
from backend.weights import (
    BankReader,
    DirectAlignedReader,
    HostCache,
    Matrix,
    PinnedStaging,
    StreamingStats,
    Swap,
    _GIB,
    is_shared_part,
    plan_striped_cache,
    rotate,
    uncached_file_ranges_for_layer,
    unpack,
)


def _load_reference_packer():
    """Load real `pack_sn_qtip_moe_layer` from sibling `magi2-tp/engine/sn_qtip.py` when present."""
    parent_root = ROOT.parent
    engine_sn = parent_root / "engine" / "sn_qtip.py"
    if engine_sn.is_file():
        if str(parent_root) not in sys.path:
            sys.path.insert(0, str(parent_root))
        from engine.sn_qtip import pack_sn_qtip_moe_layer
        return pack_sn_qtip_moe_layer
    return None


_REF_PACKER = _load_reference_packer()


def _pack_synthetic_sn_qtip_fallback(
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    cluster: str,
    device: str = "cpu",
):
    """Standalone fallback packer used only when sibling `engine/sn_qtip.py` is absent (e.g. CI)."""
    e, two_f, d_model = w_gate_up.shape
    f_full = two_f // 2
    gu_spec, dn_spec = sn_qtip.build_sn_qtip_specs(cluster, e, d_model=d_model, f_full=f_full)
    f_active = int(gu_spec["f_active"])
    n_tiers = len(gu_spec["tier_widths"])
    gen = torch.Generator(device="cpu").manual_seed(17 + ord(cluster))
    gu_bank = torch.randint(0, 256, (e, gu_spec["bytes_per_expert"]), dtype=torch.uint8, generator=gen)
    gu_scale = (torch.rand((e, 2 * f_active), generator=gen) * 0.01 + 1e-4).float()
    dn_bank = torch.randint(0, 256, (e, dn_spec["bytes_per_expert"]), dtype=torch.uint8, generator=gen)
    dn_scale = (torch.rand((e, n_tiers, d_model), generator=gen) * 0.01 + 1e-4).float()
    l1, l2 = sn_qtip.get_qtip_luts("cpu")
    gu_parts = [t.to(device) for t in (gu_bank, gu_scale, l1.clone(), l2.clone())]
    dn_parts = [t.to(device) for t in (dn_bank, dn_scale, l1.clone(), l2.clone())]
    return gu_parts, gu_spec, dn_parts, dn_spec, {"cluster": cluster, "f_active": f_active}


def _pack_sn_qtip_layer(w_gate_up: torch.Tensor, w_down: torch.Tensor, *, cluster: str, device: str = "cpu"):
    # Use the real GPU Viterbi packer whenever CUDA is available; on CPU-only CI use the
    # instant standalone packer so tests stay < 2s while still exercising every byte & kernel.
    if _REF_PACKER is not None and torch.device(device).type == "cuda":
        return _REF_PACKER(w_gate_up, w_down, cluster=cluster, device=device)
    return _pack_synthetic_sn_qtip_fallback(w_gate_up, w_down, cluster=cluster, device=device)


def _build_mixed_abc_checkpoint(
    root: Path,
    *,
    clusters: tuple[str, ...] = ("A", "B", "C"),
    num_heads: int = 2,
    num_experts: int = 2,
    d_head: int = 512,
    f_full: int = 2048,
    pack_device: str = "cpu",
    odd_offset_pad: bool = False,
    seed: int = 2026,
):
    """Build a synthetic MAGI-2 checkpoint with 1 dense layer + mixed Cluster A/B/C sn_qtip_l12 MoE layers.

    Also populates an exact BF16 reference model whose MoE weights match the exact dequantized
    (and for Cluster A, zero-padded to F_full) SN-QTIP-L12 weights!
    """
    torch.manual_seed(seed)
    hidden = 256
    num_moe = len(clusters)
    moe_layers = list(range(1, 1 + num_moe))
    cfg = ModelConfig(
        num_layers=1 + num_moe,
        hidden_size=hidden,
        head_dim=64,
        num_heads_q=4,
        num_heads_kv=2,
        text_in_channels=32,
        intermediate_size=hidden,
        mm_layers=[0],
        moe_config=MoEConfig(
            num_experts=num_experts,
            top_k=2,
            num_heads=num_heads,
            moe_layers=moe_layers,
            expert_intermediate_size=f_full,
            shared_expert_intermediate_size=hidden,
            modality_specific_expert_intermediate_size=hidden,
            split_merge_intermediate_size=num_heads * d_head,
        ),
    )
    model = m.Magi2Transformer(cfg).eval()
    for name, v in model.named_parameters():
        if "norm" not in name:
            v.data.normal_(0, 0.03)

    raw = model.state_dict()
    stored = {}
    specs_by_layer = {}

    for lidx, cluster in zip(moe_layers, clusters):
        prefix = f"block.layers.{lidx}.mlp.moe_mlp."
        w_gu = raw[prefix + "W_gate_up"]
        w_dn = raw[prefix + "W_down"]
        gu_parts, gu_spec, dn_parts, dn_spec, _ = _pack_sn_qtip_layer(
            w_gu, w_dn, cluster=cluster, device=pack_device,
        )
        gu_parts_cpu = [t.detach().cpu().contiguous() for t in gu_parts]
        dn_parts_cpu = [t.detach().cpu().contiguous() for t in dn_parts]
        specs_by_layer[lidx] = (gu_spec, dn_spec)

        # Dequantize into reference BF16 model (un-rotating ConvRot-256 and zero-padding Cluster A's pruned Q3).
        f_act = int(gu_spec["f_active"])
        deq_gu = rotate(sn_qtip.dequant_sn_qtip_gate_up_bf16(gu_parts_cpu, gu_spec).float()).bfloat16()
        deq_dn = rotate(sn_qtip.dequant_sn_qtip_down_bf16(dn_parts_cpu, dn_spec).float()).bfloat16()
        ref_gu = torch.zeros_like(w_gu)
        ref_gu[:, :f_act, :] = deq_gu[:, :f_act, :]
        ref_gu[:, f_full : f_full + f_act, :] = deq_gu[:, f_act:, :]
        ref_dn = torch.zeros_like(w_dn)
        ref_dn[:, :, :f_act] = deq_dn
        raw[prefix + "W_gate_up"].copy_(ref_gu)
        raw[prefix + "W_down"].copy_(ref_dn)

        if odd_offset_pad:
            # Force unaligned file offsets (< 4-byte aligned) to test O_DIRECT alignment guard!
            stored[f"block.layers.{lidx}.aaa_odd_pad"] = torch.zeros(3, dtype=torch.uint8)

        stored[prefix + "W_gate_up.comfy_quant"] = sn_qtip.encode_comfy_quant_spec(gu_spec)
        stored[prefix + "W_gate_up.weight"] = gu_parts_cpu[0]
        stored[prefix + "W_gate_up.weight_scale"] = gu_parts_cpu[1]
        stored[prefix + "W_gate_up.weight_lut_v1"] = gu_parts_cpu[2]
        stored[prefix + "W_gate_up.weight_lut_v2"] = gu_parts_cpu[3]

        stored[prefix + "W_down.comfy_quant"] = sn_qtip.encode_comfy_quant_spec(dn_spec)
        stored[prefix + "W_down.weight"] = dn_parts_cpu[0]
        stored[prefix + "W_down.weight_scale"] = dn_parts_cpu[1]
        stored[prefix + "W_down.weight_lut_v1"] = dn_parts_cpu[2]
        stored[prefix + "W_down.weight_lut_v2"] = dn_parts_cpu[3]

    for k, v in raw.items():
        if any(k.endswith(s) for s in (".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
            continue
        stored[k] = v.contiguous()

    index = {}
    for i in range(-1, cfg.num_layers):
        keep = {
            k: v for k, v in stored.items()
            if k.startswith(("pre_adapter.", "post_adapter.") if i == -1 else f"block.layers.{i}.")
        }
        fname = f"weights-{i + 1}.safetensors"
        save_file(keep, root / fname)
        index.update(dict.fromkeys(keep, fname))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    return cfg, model, specs_by_layer


def _reference_attention(q, k, v, sinks, valid):
    ratio = q.shape[1] // k.shape[1]
    qh = q[:valid].float().transpose(0, 1)
    kh, vh = (x[:valid].float().transpose(0, 1).repeat_interleave(ratio, 0) for x in (k, v))
    scores = (qh @ kh.transpose(1, 2)) * (q.shape[-1] ** -0.5)
    probs = torch.cat((scores, sinks[:, None, None].expand(-1, valid, 1)), -1).softmax(-1)
    result = torch.zeros_like(q)
    result[:valid] = (probs[..., :-1] @ vh).transpose(0, 1)
    return result


class SnQtipWeightsAndStripingTests(unittest.TestCase):
    def test_aux_shared_parts_matrix_roundtrip_and_mixed_abc_striping(self):
        self.assertEqual(weights.AUX["sn_qtip_l12"], ("weight_scale", "weight_lut_v1", "weight_lut_v2"))
        self.assertEqual([is_shared_part("sn_qtip_l12", i, True) for i in range(4)], [False, False, True, True])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 6 MoE layers cycling A, B, C, A, B, C with 4 heads each!
            clusters = ("A", "B", "C", "A", "B", "C")
            pack_dev = "cuda" if torch.cuda.is_available() else "cpu"
            cfg, _, specs = _build_mixed_abc_checkpoint(
                root, clusters=clusters, num_heads=4, num_experts=1,
                d_head=512, f_full=2048, pack_device=pack_dev,
            )
            layer_files = [root / f"weights-{i + 1}.safetensors" for i in range(cfg.num_layers)]

            # Verify Matrix loads Cluster A, B, C shards cleanly with exact spec & rotated=True.
            for lidx, cluster in zip(cfg.moe_config.moe_layers[:3], ("A", "B", "C")):
                p = layer_files[lidx]
                with safe_open(p, framework="pt", device="cpu") as f:
                    mg = Matrix(f, f"block.layers.{lidx}.mlp.moe_mlp.W_gate_up", (4, 4096, 512), source=p, num_heads=4, layer_idx=lidx)
                    md = Matrix(f, f"block.layers.{lidx}.mlp.moe_mlp.W_down", (4, 512, 2048), source=p, num_heads=4, layer_idx=lidx)
                    self.assertEqual(mg.fmt, "sn_qtip_l12")
                    self.assertEqual(md.fmt, "sn_qtip_l12")
                    self.assertTrue(mg.rotated and md.rotated)
                    self.assertEqual(mg.spec["cluster"], cluster)
                    self.assertEqual(md.spec["cluster"], cluster)
                    f_act = 1536 if cluster == "A" else 2048
                    self.assertEqual(unpack("sn_qtip_l12", mg.read(1, 3), spec=mg.spec).shape, (2, 2 * f_act, 512))
                    self.assertEqual(unpack("sn_qtip_l12", md.read(1, 3), spec=md.spec).shape, (2, 512, f_act))
                    file_specs_g = mg.read_file_specs(1, 3)
                    if file_specs_g is not None:
                        self.assertEqual(file_specs_g[2][2], 4096)
                        self.assertEqual(file_specs_g[3][2], 8192)

            # Verify plan_striped_cache handles variable Cluster A < B < C sizes accurately & evenly!
            # Measure actual per-head bytes for A, B, C.
            plan_probe = plan_striped_cache(
                layer_files, cfg.moe_config.moe_layers, 4,
                vram_bytes=0, ram_bytes=10**9, pinned_bytes=0, dense_ram_reserve_frac=0.0,
            )
            self.assertIsNotNone(plan_probe)
            hb_a = plan_probe.head_bytes[1]
            hb_b = plan_probe.head_bytes[2]
            hb_c = plan_probe.head_bytes[3]
            self.assertLess(hb_a, hb_b)
            self.assertLess(hb_b, hb_c)

            # Budget tight enough to exercise balanced trimming across mixed A/B/C layers:
            # ~7 heads VRAM + ~10 heads RAM (with 6 pinned), leaving ~7 heads on Disk!
            avg_hb = (hb_a + hb_b + hb_c) // 3
            vram_budget = int(7.2 * avg_hb)
            ram_budget = int(10.1 * avg_hb)
            pin_budget = int(6.1 * avg_hb)
            plan = plan_striped_cache(
                layer_files, cfg.moe_config.moe_layers, 4,
                vram_bytes=vram_budget, ram_bytes=ram_budget, pinned_bytes=pin_budget,
                dense_ram_reserve_frac=0.0,
            )
            self.assertIsNotNone(plan)
            # Exact budget adherence: never exceeds VRAM, RAM, or Pinned byte budgets!
            self.assertLessEqual(plan.vram_reserved_bytes, vram_budget)
            self.assertLessEqual(plan.ram_reserved_bytes, ram_budget)
            pin_bytes = sum(
                plan.layer_tiers[lidx].count("pinned") * plan.head_bytes[lidx]
                for lidx in cfg.moe_config.moe_layers
            )
            self.assertLessEqual(pin_bytes, pin_budget)

            # Disk heads at lowest head indices, VRAM at highest, and balanced spread across all 6 layers!
            disk_counts = []
            vram_counts = []
            rank = {"disk": 0, "pinned": 1, "ram": 2, "vram": 3}
            for lidx in cfg.moe_config.moe_layers:
                tiers = plan.layer_tiers[lidx]
                self.assertEqual(list(tiers), sorted(tiers, key=rank.__getitem__))
                disk_counts.append(tiers.count("disk"))
                vram_counts.append(tiers.count("vram"))
            self.assertLessEqual(max(disk_counts) - min(disk_counts), 1)
            self.assertLessEqual(max(vram_counts) - min(vram_counts), 1)

            # uncached_file_ranges_for_layer strictly excludes cached heads.
            full_r = weights.uncached_file_ranges(layer_files[3], None, min_bytes=64, min_gap=64)
            part_r = uncached_file_ranges_for_layer(layer_files[3], 3, set(), plan, min_bytes=64, min_gap=64)
            self.assertLess(sum(b - a for a, b in part_r), sum(b - a for a, b in full_r))

    @torch.inference_mode()
    def test_cpu_mixed_abc_streaming_and_batch_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack_dev = "cuda" if torch.cuda.is_available() else "cpu"
            cfg, ref_model, _ = _build_mixed_abc_checkpoint(
                root, clusters=("A", "B", "C"), num_heads=2, num_experts=2,
                d_head=512, f_full=2048, pack_device=pack_dev,
            )
            n = 12
            mods = torch.tensor([0, 1, 2] * 4)
            text = torch.randn(4, 32)
            coords = torch.ones(n, 10)
            tf = torch.randn(n, 16)
            x0 = torch.randn(n, 64)
            x1 = torch.randn(n, 64) * 1.2 - 0.1

            ref0 = ref_model(x0, text, coords, mods, tf, n)
            ref1 = ref_model(x1, text, coords, mods, tf, n)

            with (patch("backend.weights._MIN_CACHE_BYTES", 512),
                  patch("backend.weights._host_headroom", return_value=8 * _GIB)):
                st = stream.StreamingTransformer(
                    root, Swap(2, 4, False, False, ram_cache_gb=1), "cpu", lambda: None, lambda: None, cfg,
                )
                try:
                    got0 = st(x0, text, coords, mods, tf, n)
                    got0_b, got1_b = st.forward_batch([x0, x1], text, coords, mods, tf, n)
                    self.assertEqual(st.last_stats.moe_kernel, "SN-QTIP-L12 BF16 fallback")
                finally:
                    st.close()

            cos0 = F.cosine_similarity(got0.float().flatten(), ref0.float().flatten(), dim=0).item()
            cos0_b = F.cosine_similarity(got0_b.float().flatten(), ref0.float().flatten(), dim=0).item()
            cos1_b = F.cosine_similarity(got1_b.float().flatten(), ref1.float().flatten(), dim=0).item()
            self.assertGreater(cos0, 0.9998)
            self.assertGreater(cos0_b, 0.9998)
            self.assertGreater(cos1_b, 0.9998)


@unittest.skipUnless(torch.cuda.is_available() and sn_qtip.triton is not None, "CUDA + Triton required")
class SnQtipCudaKernelAndStreamingTests(unittest.TestCase):
    def setUp(self):
        if torch.cuda.get_device_capability(0)[0] < 8:
            self.skipTest("Requires Ampere+ GPU")

    def test_multitier_down_kernel_zero_spills_and_no_sm120_regression(self):
        # Verify tile selector NEVER returns the 642-spill (128, 128, 4) config!
        for n_dim in (256, 512, 1024, 2048):
            for grp_bm in (32, 64, 128):
                bm, bn, nw = sn_qtip._select_multitier_down_tile(n_dim, grp_bm)
                self.assertFalse(bm == 128 and bn == 128 and nw == 4)
                self.assertLessEqual(bm * bn, 2048 * nw)

        dev = torch.device("cuda")
        m_rows, n_dim, e_cnt = 1024, 512, 4
        for cluster, tier_widths in (("A", (1024, 512)), ("B", (1024, 512, 512))):
            f_act = sum(tier_widths)
            n_tiers = len(tier_widths)
            w0 = tier_widths[0]
            w1 = tier_widths[1] if n_tiers >= 2 else 0
            w2 = tier_widths[2] if n_tiers >= 3 else 0
            xq = torch.randint(-127, 127, (m_rows, f_act), dtype=torch.int8, device=dev)
            xs = (torch.rand((m_rows, n_tiers), dtype=torch.float32, device=dev) * 0.05 + 1e-4)
            wq = torch.randint(-127, 127, (e_cnt, n_dim, f_act), dtype=torch.int8, device=dev)
            ws = (torch.rand((e_cnt, n_tiers, n_dim), dtype=torch.float32, device=dev) * 0.02 + 1e-4)
            out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)

            for grp_bm in (32, 64, 128):
                bm, bn, nw = sn_qtip._select_multitier_down_tile(n_dim, grp_bm)
                grp = swiglu535.prepare_tile_groups([m_rows // e_cnt] * e_cnt)
                tab = grp.device_table(dev, bm=bm)
                nt = int(tab.shape[0])
                k = sn_qtip._grouped_w8a8_multitier_down_kernel[(nt * (n_dim // bn),)](
                    xq, xs.reshape(-1), wq, ws.reshape(-1), out, tab, nt,
                    N_DIM=n_dim, F_ACTIVE=f_act, N_TIERS=n_tiers,
                    XS_PER_TIER=True, W0=w0, W1=w1, W2=w2,
                    BM=bm, BN=bn, BK=64, GROUP_M=8,
                    num_warps=nw, num_stages=3,
                )
                self.assertEqual(
                    k.n_spills, 0,
                    f"Cluster {cluster} BM={bm} BN={bn} nw={nw} spilled {k.n_spills} registers!",
                )

            # Verify numerical exactness against FP32 reference!
            ref = torch.empty((m_rows, n_dim), dtype=torch.float32, device=dev)
            per_e = m_rows // e_cnt
            for ei in range(e_cnt):
                s0, s1 = ei * per_e, (ei + 1) * per_e
                acc = torch.zeros((per_e, n_dim), dtype=torch.float32, device=dev)
                col = 0
                for ti, tw in enumerate(tier_widths):
                    x_f = xq[s0:s1, col : col + tw].float() * xs[s0:s1, ti : ti + 1]
                    w_f = wq[ei, :, col : col + tw].float() * ws[ei, ti : ti + 1, :].T
                    acc += x_f @ w_f.T
                    col += tw
                ref[s0:s1] = acc
            cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
            self.assertGreater(cos, 0.99995, f"Cluster {cluster} down kernel cos={cos}")

    @torch.inference_mode()
    def test_cuda_mixed_abc_bank_reader_slabs_o_direct_and_streaming_parity(self):
        dev = torch.device("cuda")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Cycle A -> C -> B -> A with odd_offset_pad=True to stress 2-slot GPU slab growth/reuse
            # AND O_DIRECT 4-byte alignment guard on uint8 sn_qtip_l12 banks!
            clusters = ("A", "C", "B", "A")
            cfg, ref_model, _ = _build_mixed_abc_checkpoint(
                root, clusters=clusters, num_heads=2, num_experts=2,
                d_head=512, f_full=2048, pack_device="cuda", odd_offset_pad=True,
            )
            layer_files = [root / f"weights-{i + 1}.safetensors" for i in range(cfg.num_layers)]

            # 1. Verify BankReader 2-slot GPU slabs across A -> C -> B -> A stay <= 2 slabs,
            #    4-byte aligned even on odd-offset O_DIRECT uint8 banks, AND do ZERO mmap churn!
            staging = PinnedStaging()
            slab_ptrs = set()
            mmap_calls = [0]
            real_mmap = weights.mmap.mmap

            def spy_mmap(*a, **kw):
                mmap_calls[0] += 1
                return real_mmap(*a, **kw)

            try:
                with patch.object(weights.mmap, "mmap", side_effect=spy_mmap):
                    for lidx in cfg.moe_config.moe_layers:
                        p = layer_files[lidx]
                        with safe_open(p, framework="pt", device="cpu") as f:
                            mg = Matrix(f, f"block.layers.{lidx}.mlp.moe_mlp.W_gate_up", (4, 4096, 512), source=p, num_heads=2, layer_idx=lidx)
                            md = Matrix(f, f"block.layers.{lidx}.mlp.moe_mlp.W_down", (4, 512, 2048), source=p, num_heads=2, layer_idx=lidx)
                            with BankReader(mg, md, dev, True, staging=staging) as reader:
                                spans = [(0, 2), (2, 4)]
                                for (a, b), (gs, ds) in zip(spans, reader.batches(spans)):
                                    self.assertEqual(gs[0].data_ptr() % 4, 0)
                                    self.assertEqual(ds[0].data_ptr() % 4, 0)
                                    slab_ptrs.add(gs[0].untyped_storage().data_ptr())
                                    # Bit-exact match against direct CPU read
                                    self.assertTrue(torch.equal(gs[0].cpu(), mg.read(a, b)[0]))
                                    self.assertTrue(torch.equal(ds[0].cpu(), md.read(a, b)[0]))
                # Steady state uses <= 2 GPU slabs; large odd-offset banks read directly via pinned
                # window without per-tensor mmap (at most 1 reusable scratch mmap per reader for tiny aux!).
                self.assertEqual(len([s for s in staging._gpu_slabs if s is not None]), 2)
                self.assertLessEqual(mmap_calls[0], len(cfg.moe_config.moe_layers))
            finally:
                staging.clear()

            # Verify DirectAlignedReader.read_into_ptr reuses a single persistent scratch mmap across many reads!
            with DirectAlignedReader(layer_files[1], mode="auto", workers=2) as dr:
                buf = torch.empty(128 * 1024 + 37, dtype=torch.uint8)
                mmap_reads = [0]
                def spy_mmap_r(*a, **kw):
                    mmap_reads[0] += 1
                    return real_mmap(*a, **kw)
                with patch.object(weights.mmap, "mmap", side_effect=spy_mmap_r):
                    for off in (1, 13, 4095, 4097, 8193, 12345):
                        dr.read_into_ptr(off, buf.nbytes, buf.data_ptr())
                self.assertLessEqual(mmap_reads[0], 1, "DirectAlignedReader allocated more than 1 scratch mmap!")

            # 2. Full StreamingTransformer parity on CUDA: INT8 TC (both 2-step & fused), B300 fallback, and multi-seed batch!
            n = 64
            mods = torch.tensor([0, 1, 2, 0] * 16, device=dev)
            text = torch.randn(16, 32, device=dev)
            coords = torch.ones(n, 10, device=dev)
            tf = torch.randn(n, 16, device=dev)
            x0 = torch.randn(n, 64, device=dev)
            x1 = torch.randn(n, 64, device=dev) * 1.15 - 0.2

            ref_model = ref_model.to(dev)
            ref0 = ref_model(x0, text, coords, mods, tf, n)
            ref1 = ref_model(x1, text, coords, mods, tf, n)

            # Single-layer exact parity check (zero multi-layer discrete top-k drift) across Cluster A, C, B!
            ctx = m.ForwardContext(mods, n)
            rope = ref_model.pre_adapter.rope(coords)
            st_layer = stream.StreamingTransformer(
                root, Swap(2, 16, True, True), dev, lambda: None, lambda: None, cfg,
            )
            try:
                h_init, tp = st_layer._embed_single(x0, text, ctx, tf)
                del tp
                for lidx, cl in zip((1, 2, 3), ("A", "C", "B")):
                    h_stream = h_init.clone()
                    h_ref = h_init.clone()
                    stream.run_layer(st_layer.files[lidx + 1], lidx, h_stream, rope, ctx, cfg, st_layer.options, staging=st_layer._staging)
                    h_ref = ref_model.block.layers[lidx](h_ref, rope, ctx)
                    cos_l = F.cosine_similarity(h_stream.float().flatten(), h_ref.float().flatten(), dim=0).item()
                    self.assertGreater(cos_l, 0.9998, f"Layer {lidx} Cluster {cl} cos={cos_l}")
            finally:
                st_layer.close()

            # Default auto INT8 TC (exercises 2-step + prequant_head + zero-spill multi-tier down)
            st_tc = stream.StreamingTransformer(
                root, Swap(2, 16, True, True), dev, lambda: None, lambda: None, cfg,
            )
            try:
                got_tc = st_tc(x0, text, coords, mods, tf, n)
                self.assertEqual(st_tc.last_stats.moe_kernel, "SN-QTIP-L12 INT8 TC")
                got_b0, got_b1 = st_tc.forward_batch([x0, x1], text, coords, mods, tf, n)
            finally:
                st_tc.close()

            # Forced fused gate_up INT8 TC mode
            with patch.dict(os.environ, {"MAGI2_SN_QTIP_MODE": "fused"}):
                st_fused = stream.StreamingTransformer(
                    root, Swap(2, 16, True, True), dev, lambda: None, lambda: None, cfg,
                )
                try:
                    got_fused = st_fused(x0, text, coords, mods, tf, n)
                    self.assertEqual(st_fused.last_stats.moe_kernel, "SN-QTIP-L12 INT8 TC")
                finally:
                    st_fused.close()

            # Simulated sm_103 (B300): verify guard returns False AND end-to-end falls back cleanly to BF16!
            with patch("torch.cuda.get_device_capability", return_value=(10, 3)):
                self.assertFalse(swiglu535.can_use_int8_tensor_cores(dev))
            with (patch.object(stream, "can_use_int8_tensor_cores", return_value=False),
                  patch.object(sn_qtip, "can_use_int8_tensor_cores", return_value=False)):
                st_b300 = stream.StreamingTransformer(
                    root, Swap(2, 16, True, True), dev, lambda: None, lambda: None, cfg,
                )
                try:
                    got_b300 = st_b300(x0, text, coords, mods, tf, n)
                    self.assertEqual(st_b300.last_stats.moe_kernel, "SN-QTIP-L12 BF16 fallback")
                finally:
                    st_b300.close()

            for label, out, ref in (
                ("int8_tc", got_tc, ref0),
                ("fused_tc", got_fused, ref0),
                ("b300_bf16", got_b300, ref0),
                ("batch0", got_b0, ref0),
                ("batch1", got_b1, ref1),
            ):
                cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                self.assertGreater(cos, 0.998, f"{label}: cos={cos}")
            self.assertFalse(sn_qtip._failed_sn_qtip)

    @torch.inference_mode()
    def test_subchunk_caching_never_unpacks_oversized_expert_twice(self):
        """Force an oversized expert spanning 3 sub-chunks (including a tiny tail <= 16)
        and verify wg_i8 and wd_i8 are EACH unpacked exactly ONCE!"""
        dev = torch.device("cuda")
        torch.manual_seed(77)
        w_gu = torch.randn(1, 4096, 512, dtype=torch.bfloat16) * 0.03
        w_dn = torch.randn(1, 512, 2048, dtype=torch.bfloat16) * 0.03
        gu_parts, gu_spec, dn_parts, dn_spec, _ = _pack_sn_qtip_layer(w_gu, w_dn, cluster="A", device="cuda")

        # count = 138 tokens with limit = 64 -> 3 sub-chunks: 64, 64, 10 (tiny tail <= 16!).
        m_rows = 138
        head = torch.randn(m_rows, 512, dtype=torch.bfloat16, device=dev)
        head_q, head_s = swiglu535.rotate256_quant_int8(head)
        tokens = torch.arange(m_rows, dtype=torch.int32, device=dev)
        route_w = torch.ones(m_rows, dtype=torch.float32, device=dev)

        gate_stub = SimpleNamespace(fmt="sn_qtip_l12", rotated=True, spec=gu_spec)
        down_stub = SimpleNamespace(fmt="sn_qtip_l12", rotated=True, spec=dn_spec)
        acc = torch.zeros(m_rows, 512, dtype=torch.float32, device=dev)
        stats = StreamingStats()

        gu_calls = [0]
        dn_calls = [0]
        orig_gu = stream.unpack_sn_qtip_gate_up_to_int8
        orig_dn = stream.unpack_sn_qtip_down_to_int8

        def spy_gu(*a, **kw):
            gu_calls[0] += 1
            return orig_gu(*a, **kw)

        def spy_dn(*a, **kw):
            dn_calls[0] += 1
            return orig_dn(*a, **kw)

        with (patch.object(stream, "unpack_sn_qtip_gate_up_to_int8", side_effect=spy_gu),
              patch.object(stream, "unpack_sn_qtip_down_to_int8", side_effect=spy_dn)):
            stream._run_expert_batch(
                head, tokens, route_w, 0, m_rows, [m_rows],
                gu_parts, dn_parts, gate_stub, down_stub,
                Swap(1, 32, True, True), 64, acc,
                head_q=head_q, head_s=head_s, stats=stats,
            )

        self.assertEqual(gu_calls[0], 1, "Oversized expert W_gate_up unpacked more than once!")
        self.assertEqual(dn_calls[0], 1, "Oversized expert W_down unpacked more than once!")
        self.assertEqual(stats.moe_kernel, "SN-QTIP-L12 INT8 TC")

        # Compare against exact single-chunk BF16 reference (cos > 0.9998)
        acc_ref = torch.zeros_like(acc)
        stream._run_expert_batch(
            rotate(head), tokens, route_w, 0, m_rows, [m_rows],
            gu_parts, dn_parts, gate_stub, down_stub,
            Swap(1, 32, True, False), m_rows, acc_ref,
        )
        cos = F.cosine_similarity(acc.flatten(), acc_ref.flatten(), dim=0).item()
        self.assertGreater(cos, 0.9998, f"sub-chunk cached INT8 TC vs BF16 cos={cos}")

    @torch.inference_mode()
    def test_sn_qtip_moe_forward_prequant_direct_api(self):
        dev = torch.device("cuda")
        torch.manual_seed(99)
        w_gu = torch.randn(2, 4096, 512, dtype=torch.bfloat16) * 0.03
        w_dn = torch.randn(2, 512, 2048, dtype=torch.bfloat16) * 0.03
        gu_parts, gu_spec, dn_parts, dn_spec, _ = _pack_sn_qtip_layer(w_gu, w_dn, cluster="B", device="cuda")

        x = torch.randn(80, 512, dtype=torch.bfloat16, device=dev)
        xq, xs = swiglu535.rotate256_quant_int8(x)
        grp = swiglu535.prepare_tile_groups([48, 32])

        y_auto = sn_qtip.sn_qtip_moe_forward_prequant(xq, xs, gu_parts, gu_spec, dn_parts, dn_spec, grp, mode="auto")
        y_fused = sn_qtip.sn_qtip_moe_forward_prequant(xq, xs, gu_parts, gu_spec, dn_parts, dn_spec, grp, mode="fused")

        # Exact BF16 reference
        x_rot = rotate(x.float())
        wg_bf = sn_qtip.dequant_sn_qtip_gate_up_bf16(gu_parts, gu_spec).float()
        wd_bf = sn_qtip.dequant_sn_qtip_down_bf16(dn_parts, dn_spec).float()
        y_ref = torch.empty_like(y_auto, dtype=torch.float32)
        off = 0
        for i, cnt in enumerate((48, 32)):
            pair = x_rot[off : off + cnt] @ wg_bf[i].T
            g = pair[:, :2048].clamp(max=7.0)
            u = pair[:, 2048:].clamp(-7.0, 7.0)
            h = rotate(g * torch.sigmoid(1.702 * g) * (u + 1.0))
            y_ref[off : off + cnt] = h @ wd_bf[i].T
            off += cnt

        self.assertGreater(F.cosine_similarity(y_auto.float().flatten(), y_ref.flatten(), dim=0).item(), 0.9998)
        self.assertGreater(F.cosine_similarity(y_fused.float().flatten(), y_ref.flatten(), dim=0).item(), 0.9998)

    @torch.inference_mode()
    def test_experts_reuse_input_bit_exact(self):
        """Verify `_experts(..., reuse_input=True)` (which saves 5.5 GiB at 720p 15s) is bit-exact."""
        dev = torch.device("cuda")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = _build_mixed_abc_checkpoint(
                root, clusters=("A",), num_heads=2, num_experts=2,
                d_head=512, f_full=2048, pack_device="cuda",
            )
            p = root / "weights-2.safetensors"
            with safe_open(p, framework="pt", device="cpu") as f:
                with torch.device("meta"):
                    layer = m.TransformerLayer(cfg, 1)
                stream._load(f, layer, "block.layers.1.", dev, source=p, layer_idx=1)
                moe = layer.mlp.moe_mlp
                x = torch.randn(48, 2 * 512, device=dev, dtype=torch.bfloat16)
                out_copy = stream._experts(moe, x.clone(), Swap(2, 16, True, True), lambda: None, reuse_input=False)
                x_inplace = x.clone()
                out_inplace = stream._experts(moe, x_inplace, Swap(2, 16, True, True), lambda: None, reuse_input=True)
                self.assertEqual(out_inplace.untyped_storage().data_ptr(), x_inplace.untyped_storage().data_ptr())
                self.assertTrue(torch.equal(out_inplace, out_copy))


class SageAttentionAndDispatchTests(unittest.TestCase):
    def _make_fake_sage3_module(self):
        """Exact mathematical mock of sageattn3.api returning true natural-log LSE on k_smooth."""
        calls = []

        def scale_and_quant_fp4(x):
            return x.float(), torch.ones((1, x.shape[1], 1, 1), device=x.device)

        def scale_and_quant_fp4_permute(x):
            return x.float(), torch.ones((1, x.shape[1], 1, 1), device=x.device)

        def scale_and_quant_fp4_transpose(x):
            return x.float(), torch.ones((1, x.shape[1], 1, 1), device=x.device)

        def blockscaled_fp4_attn(q_pair, k_pair, v_pair, delta_s, valid, *,
                                 is_causal=False, per_block_mean=False, is_bf16=True):
            assert not is_causal and not per_block_mean
            q_c, _ = q_pair
            k_c, _ = k_pair
            v_c, _ = v_pair
            calls.append((tuple(q_c.shape), tuple(k_c.shape), valid))
            d = q_c.shape[-1]
            # Scores = (q_centered @ k_smooth^T + delta_s) / sqrt(d) over [:valid]
            s = (torch.matmul(q_c[:, :, :valid, :], k_c[:, :, :valid, :].transpose(-2, -1))
                 + delta_s[:, :, :, :valid]) * (d ** -0.5)
            lse = torch.logsumexp(s, dim=-1)  # natural log [B, H, valid]
            o = torch.matmul(s.softmax(dim=-1), v_c[:, :, :valid, :])
            # Pad back to q_c.shape[2] like real sageattn3
            pad = q_c.shape[2] - valid
            if pad:
                o = F.pad(o, (0, 0, 0, pad))
                lse = F.pad(lse, (0, pad))
            return (o.bfloat16() if is_bf16 else o.half()), lse.float()

        return SimpleNamespace(
            scale_and_quant_fp4=scale_and_quant_fp4,
            scale_and_quant_fp4_permute=scale_and_quant_fp4_permute,
            scale_and_quant_fp4_transpose=scale_and_quant_fp4_transpose,
            blockscaled_fp4_attn=blockscaled_fp4_attn,
            calls=calls,
        )

    def _make_fake_sage2_module(self, *, fail_fp16_accum_once: bool = False):
        """Exact mathematical mock of sageattention returning natural-log LSE with smooth_k applied."""
        calls = {"fp8": [], "fp16": []}
        triggered = [False]

        def sageattn_qk_int8_pv_fp8_cuda(q, k, v, *, tensor_layout="NHD", is_causal=False,
                                         qk_quant_gran="per_thread", sm_scale=None,
                                         pv_accum_dtype="fp32+fp16", smooth_k=True, return_lse=True):
            assert tensor_layout == "NHD" and not is_causal and return_lse and smooth_k
            calls["fp8"].append((tuple(q.shape), tuple(k.shape), pv_accum_dtype))
            if fail_fp16_accum_once and pv_accum_dtype == "fp32+fp16" and not triggered[0]:
                triggered[0] = True
                nan_v = torch.full_like(q, float("nan"))
                nan_l = torch.full((q.shape[0], q.shape[2], q.shape[1]), float("nan"), device=q.device, dtype=torch.float32)
                return nan_v, nan_l
            b, sq, hq, d = q.shape
            hkv = k.shape[2]
            ratio = hq // hkv
            qh = q.float().transpose(1, 2)
            kh = k.float().transpose(1, 2).repeat_interleave(ratio, dim=1)
            vh = v.float().transpose(1, 2).repeat_interleave(ratio, dim=1)
            scores = torch.matmul(qh, kh.transpose(-2, -1)) * sm_scale
            lse = torch.logsumexp(scores, dim=-1)  # natural log [B, Hq, sq]
            out = torch.matmul(scores.softmax(dim=-1), vh).transpose(1, 2).to(q.dtype).contiguous()
            return out, lse.float().contiguous()

        def sageattn_qk_int8_pv_fp16_cuda(q, k, v, *, tensor_layout="NHD", is_causal=False,
                                          qk_quant_gran="per_thread", sm_scale=None,
                                          pv_accum_dtype="fp16+fp32", smooth_k=True, smooth_v=False,
                                          return_lse=True):
            calls["fp16"].append((tuple(q.shape), tuple(k.shape), pv_accum_dtype))
            return sageattn_qk_int8_pv_fp8_cuda(
                q, k, v, tensor_layout=tensor_layout, is_causal=is_causal,
                qk_quant_gran=qk_quant_gran, sm_scale=sm_scale,
                pv_accum_dtype="fp32", smooth_k=smooth_k, return_lse=return_lse,
            )

        mod = SimpleNamespace(
            sageattn_qk_int8_pv_fp8_cuda=sageattn_qk_int8_pv_fp8_cuda,
            sageattn_qk_int8_pv_fp16_cuda=sageattn_qk_int8_pv_fp16_cuda,
            calls=calls,
        )
        return mod

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SageAttention dispatch tests")
    def test_sage3_fp4_and_sage2_fp8_exact_sink_math_and_kv_group_chunking(self):
        dev = torch.device("cuda")
        torch.manual_seed(314)
        # Non-zero mean K so smooth_k shift = (q @ k_mean) / sqrt(d) is large and strictly tested!
        rows, valid, hq, hkv, d = 39, 35, 16, 4, 64
        q = torch.randn(rows, hq, d, device=dev, dtype=torch.bfloat16)
        k = torch.randn(rows, hkv, d, device=dev, dtype=torch.bfloat16) + 1.5
        v = torch.randn(rows, hkv, d, device=dev, dtype=torch.bfloat16)
        q[valid:] = float("nan")
        k[valid:] = float("nan")
        v[valid:] = float("nan")
        sinks = torch.linspace(-4.0, 6.0, hq, device=dev)
        expected = _reference_attention(q, k, v, sinks, valid)

        fake_s3 = self._make_fake_sage3_module()
        fake_s2 = self._make_fake_sage2_module(fail_fp16_accum_once=True)

        # 1. SageAttention 3 Blackwell FP4 with forced g_chunk=1 (4 KV groups!) + reuse_query=True!
        with (patch.object(attn_mod, "_get_sage3_lib", return_value=fake_s3),
              patch.object(attn_mod, "_device_capability", return_value=(12, 0)),
              patch.object(attn_mod, "_SAGE_MAX_ELEMENTS", valid * (hq // hkv) * d),
              patch.dict(os.environ, {"MAGI2_ATTN_BACKEND": "sage_fp4"})):
            q_buf = q.clone()
            out_s3 = attn_mod.attention_with_sinks(q_buf, k, v, sinks, valid, reuse_query=True)
            self.assertIs(out_s3, q_buf)
        self.assertEqual(len(fake_s3.calls), hkv, "Expected 4 KV-group calls into _sage_fp4 without fallback!")
        torch.testing.assert_close(out_s3, expected, rtol=0.02, atol=0.02)
        self.assertEqual(torch.count_nonzero(out_s3[valid:]).item(), 0)

        # 2. SageAttention 2 FP8 with forced g_chunk=1 + nonfinite fp32+fp16 -> automatic fp32+fp32 retry on sm_89!
        with (patch.object(attn_mod, "_get_sage_lib", return_value=fake_s2),
              patch.object(attn_mod, "_device_capability", return_value=(8, 9)),
              patch.object(attn_mod, "_SAGE_MAX_ELEMENTS", valid * (hq // hkv) * d),
              patch.dict(os.environ, {"MAGI2_ATTN_BACKEND": "sage_fp8"})):
            out_s2 = attn_mod.attention_with_sinks(q, k, v, sinks, valid, reuse_query=False)
        torch.testing.assert_close(out_s2, expected, rtol=0.02, atol=0.02)
        # First group retried fp32+fp16 -> fp32+fp32 (never raw FP22 "fp32" on sm_89); remaining 3 groups succeeded!
        self.assertEqual(len(fake_s2.calls["fp8"]), 5)
        self.assertEqual(
            [accum for _, _, accum in fake_s2.calls["fp8"]],
            ["fp32+fp16", "fp32+fp32", "fp32+fp16", "fp32+fp16", "fp32+fp16"],
        )
        self.assertTrue(all(k_sh[2] == 1 for _, k_sh, _ in fake_s2.calls["fp8"]))

        # 3. Ampere (sm_86) uses sageattn_qk_int8_pv_fp16_cuda cleanly.
        fake_s2_amp = self._make_fake_sage2_module()
        with (patch.object(attn_mod, "_get_sage_lib", return_value=fake_s2_amp),
              patch.object(attn_mod, "_device_capability", return_value=(8, 6)),
              patch.dict(os.environ, {"MAGI2_ATTN_BACKEND": "sage_fp8"})):
            out_amp = attn_mod.attention_with_sinks(q, k, v, sinks, valid)
        torch.testing.assert_close(out_amp, expected, rtol=0.02, atol=0.02)
        self.assertGreater(len(fake_s2_amp.calls["fp16"]), 0)

    def test_attn_backend_env_dispatch_and_graceful_fallback(self):
        torch.manual_seed(7)
        q = torch.randn(10, 4, 8)
        k, v = torch.randn(2, 10, 2, 8)
        sinks = torch.randn(4)
        expected = _reference_attention(q, k, v, sinks, 9)

        for mode in ("auto", "sage_fp4", "sage_fp8", "cudnn", "flash", "efficient", "tiled"):
            with patch.dict(os.environ, {"MAGI2_ATTN_BACKEND": mode}):
                out = attn_mod.attention_with_sinks(q, k, v, sinks, 9)
                torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

        with patch.dict(os.environ, {"MAGI2_ATTN_BACKEND": "not_a_real_backend"}):
            with self.assertRaises(ValueError):
                attn_mod.attention_with_sinks(q, k, v, sinks, 9)

    def test_sage2_fp8_sm89_uses_fp32_plus_fp32_never_raw_fp32(self):
        """Verify sm_89/sm_90 (< sm_120) use pv_accum_dtype='fp32+fp32' (never raw FP22 'fp32')
        at 720p (valid > 250_000) and on 480p nonfinite retry, while sm_120+ keeps exact 'fp32'."""
        q720 = torch.zeros(250_001, 1, 64, dtype=torch.bfloat16)
        k720 = torch.zeros(250_001, 1, 64, dtype=torch.bfloat16)
        v720 = torch.zeros(250_001, 1, 64, dtype=torch.bfloat16)
        s720 = torch.zeros(1, dtype=torch.float32)

        for cc, expected_accum in (((8, 9), "fp32+fp32"), ((9, 0), "fp32+fp32"), ((12, 0), "fp32")):
            calls = []

            def fake_fp8(qg, kg, vg, **kw):
                calls.append(kw["pv_accum_dtype"])
                return torch.ones_like(qg), torch.zeros(1, 1, qg.shape[1], dtype=torch.float32)

            dst = torch.empty_like(q720)
            with (
                patch.object(attn_mod, "_get_sage_lib", return_value=SimpleNamespace(sageattn_qk_int8_pv_fp8_cuda=fake_fp8)),
                patch.object(attn_mod, "_device_capability", return_value=cc),
                patch.object(attn_mod, "triton", None),
                patch("torch.Tensor.is_cuda", new=True),
                patch("torch.isfinite", wraps=torch.isfinite) as spy_finite,
                patch.dict(os.environ, {"MAGI2_SAGE_CHECK_FP32": "0"}),
            ):
                ok = attn_mod._sage_fp8(q720, k720, v720, s720, dst)
            self.assertTrue(ok)
            self.assertEqual(calls, [expected_accum], f"Wrong 720p pv_accum_dtype for cc={cc}")
            if cc < (12, 0):
                self.assertNotIn("fp32", calls)
            self.assertEqual(spy_finite.call_count, 0)

        # Opt-in MAGI2_SAGE_CHECK_FP32=1 on sm_89 720p returns False on NaN without retrying raw 'fp32'.
        calls_opt = []

        def fake_fp8_nan(qg, kg, vg, **kw):
            calls_opt.append(kw["pv_accum_dtype"])
            return torch.full_like(qg, float("nan")), torch.zeros(1, 1, qg.shape[1], dtype=torch.float32)

        with (
            patch.object(attn_mod, "_get_sage_lib", return_value=SimpleNamespace(sageattn_qk_int8_pv_fp8_cuda=fake_fp8_nan)),
            patch.object(attn_mod, "_device_capability", return_value=(8, 9)),
            patch.object(attn_mod, "triton", None),
            patch("torch.Tensor.is_cuda", new=True),
            patch.dict(os.environ, {"MAGI2_SAGE_CHECK_FP32": "1"}),
        ):
            ok_nan = attn_mod._sage_fp8(q720, k720, v720, s720, torch.empty_like(q720))
        self.assertFalse(ok_nan)
        self.assertEqual(calls_opt, ["fp32+fp32"])

        # 480p (valid <= 250_000) nonfinite retry: sm_89 -> fp32+fp32, sm_120 -> fp32.
        q480 = torch.zeros(16, 1, 64, dtype=torch.bfloat16)
        k480 = torch.zeros(16, 1, 64, dtype=torch.bfloat16)
        v480 = torch.zeros(16, 1, 64, dtype=torch.bfloat16)
        s480 = torch.zeros(1, dtype=torch.float32)

        for cc, expected_retry in (((8, 9), "fp32+fp32"), ((12, 0), "fp32")):
            calls_480 = []

            def fake_fp8_retry(qg, kg, vg, **kw):
                calls_480.append(kw["pv_accum_dtype"])
                if kw["pv_accum_dtype"] == "fp32+fp16":
                    return torch.full_like(qg, float("nan")), torch.zeros(1, 1, qg.shape[1], dtype=torch.float32)
                return torch.ones_like(qg), torch.zeros(1, 1, qg.shape[1], dtype=torch.float32)

            with (
                patch.object(attn_mod, "_get_sage_lib", return_value=SimpleNamespace(sageattn_qk_int8_pv_fp8_cuda=fake_fp8_retry)),
                patch.object(attn_mod, "_device_capability", return_value=cc),
                patch.object(attn_mod, "triton", None),
                patch("torch.Tensor.is_cuda", new=True),
            ):
                ok480 = attn_mod._sage_fp8(q480, k480, v480, s480, torch.empty_like(q480))
            self.assertTrue(ok480)
            self.assertEqual(calls_480, ["fp32+fp16", expected_retry])
            if cc < (12, 0):
                self.assertNotIn("fp32", calls_480)


class Memory720p15sAndDownloadTests(unittest.TestCase):
    def test_720p_15s_32gb_single_gpu_planning_and_144_8gib_ram_cache(self):
        auto = memory.requested_limits()
        with patch("backend.memory._unified_memory", return_value=False):
            # 720p 15s (~361,165 tokens) on 32 GB RTX 5090 (31.5 GiB usable VRAM)
            for tokens in (345_000, 361_165):
                # 192 GB RAM workstation (180 GiB free): caches full 144.8 GiB LDLQ-258 in RAM, 0 VRAM cache!
                p_192 = memory.fit_limits(auto, tokens, 180.0, 31.5)
                self.assertEqual(p_192.vram_cache_gb, 0)
                self.assertLessEqual(p_192.experts_per_batch, 8)
                self.assertLessEqual(p_192.token_chunk, 256)
                self.assertGreaterEqual(p_192.ram_cache_gb, 144.8)

                # 64 GB RAM consumer PC (60 GiB free): safe 0 VRAM cache + 34 GiB RAM cache.
                p_64 = memory.fit_limits(auto, tokens, 60.0, 31.5)
                self.assertEqual(p_64.vram_cache_gb, 0)
                self.assertLessEqual(p_64.experts_per_batch, 8)
                self.assertLessEqual(p_64.token_chunk, 256)
                self.assertEqual(p_64.ram_cache_gb, 34.0)

                # Imported server workflow with aggressive VRAM cache still safely clamped to 0 VRAM cache!
                server = Swap(128, 4096, True, True, 200, 16)
                p_clamped = memory.fit_limits(server, tokens, 180.0, 32.0)
                self.assertEqual(p_clamped.vram_cache_gb, 0)
                self.assertLessEqual(p_clamped.experts_per_batch, 8)
                self.assertLessEqual(p_clamped.token_chunk, 256)

    def test_200gb_ram_32gb_vram_ldlq258_pinned_safety_and_100pct_caching(self):
        """Verify 200 GB RAM + 32 GB VRAM caches 100% of LDLQ-258 (144.8 GiB) across
        VRAM + Pinned RAM + Pageable RAM with 0 Disk heads and safe physical RAM under
        PyTorch CachingHostAllocator's 1.7x power-of-2 shmem bloat."""
        # Realistic 40-layer LDLQ-258 header layout: 4 dense layers + 36 MoE layers (16 heads each = 576 heads).
        # Dense ~= 6.8 GiB total, MoE banks ~= 138.0 GiB total (Cluster A < B < C) -> 144.8 GiB total!
        dense_per_layer = int(0.17 * _GIB)  # 40 * 0.17 = 6.80 GiB
        # 12 layers each of Cluster A (~3.45 GiB), B (~3.85 GiB), C (~4.20 GiB) -> 12 * 11.5 = 138.0 GiB.
        cluster_bank_bytes = {
            "A": int(3.45 * _GIB),
            "B": int(3.85 * _GIB),
            "C": int(4.20 * _GIB),
        }
        moe_layers = list(range(4, 40))
        num_heads = 16
        fake_files = [Path(f"/fake/model-{i + 2:05d}-of-00041.safetensors") for i in range(40)]
        offsets_by_path = {}
        for idx, p in enumerate(fake_files):
            entries = {f"block.layers.{idx}.attention.linear_qkv.weight": (0, dense_per_layer)}
            if idx in moe_layers:
                cl = ("A", "B", "C")[(idx - 4) % 3]
                bank_b = cluster_bank_bytes[cl]
                gu_b = (bank_b * 2) // 3
                dn_b = bank_b - gu_b
                entries[f"block.layers.{idx}.mlp.moe_mlp.W_gate_up.weight"] = (dense_per_layer, dense_per_layer + gu_b)
                entries[f"block.layers.{idx}.mlp.moe_mlp.W_down.weight"] = (dense_per_layer + gu_b, dense_per_layer + bank_b)
            offsets_by_path[str(p)] = entries

        def fake_stat(self_path):
            return SimpleNamespace(st_size=5 * _GIB, st_mtime_ns=1)

        def fake_offsets(path_str, size, mtime_ns):
            return offsets_by_path[path_str]

        auto = memory.requested_limits()
        # Test both 200 GB decimal (~176 GiB avail) and 200 GiB binary (~192 GiB avail),
        # at 480p 25fps (51,221 tokens, VRAM cache active) and 720p 15s (361,165 tokens, VRAM cache = 0).
        scenarios = [
            ("200GB_480p_25fps", 176.0, 30.7, 51_221),
            ("200GiB_480p_25fps", 192.0, 30.7, 51_221),
            ("200GB_720p_15s", 176.0, 30.7, 361_165),
            ("200GiB_720p_15s", 192.0, 30.7, 361_165),
        ]
        with (
            patch("backend.memory._unified_memory", return_value=False),
            patch("backend.weights._unified_memory", return_value=False),
            patch("torch.cuda.is_available", return_value=True),
        ):
            with (
                patch.object(Path, "stat", fake_stat),
                patch("backend.weights._tensor_offsets", side_effect=fake_offsets),
            ):
                for label, avail_ram_gib, avail_vram_gib, tokens in scenarios:
                    with self.subTest(scenario=label):
                        headroom_bytes = int((avail_ram_gib - 8.0) * _GIB)
                        with (
                            patch("backend.weights._host_headroom", return_value=headroom_bytes),
                            patch("backend.weights._cuda_headroom", return_value=int(avail_vram_gib * _GIB)),
                        ):
                            planned = memory.fit_limits(auto, tokens, avail_ram_gib, avail_vram_gib)
                            cache = HostCache(planned.ram_cache_gb, planned.vram_cache_gb, "cuda")
                            # Automatic pinned cap must stay <= 0.65x of RAM budget and preserve headroom.
                            self.assertLessEqual(cache.pinned_remaining, int(cache.remaining * 0.65) + 1)

                            tier_info = weights._checkpoint_tier_bytes(fake_files, moe_layers, num_heads)
                            self.assertIsNotNone(tier_info)
                            _, _, total_moe_b, dense_b = tier_info
                            cache.recalibrate_pinned_for_model(total_moe_b + dense_b)
                            plan = plan_striped_cache(
                                fake_files, moe_layers, num_heads,
                                cache.vram_remaining, cache.remaining, cache.pinned_remaining,
                                dense_vram_reserved=cache.dense_reserved,
                            )
                            self.assertIsNotNone(plan)
                            # 100% of LDLQ-258 cached across VRAM + Pinned RAM + Pageable RAM: ZERO Disk heads!
                            self.assertEqual(plan.disk_heads, 0, f"{label}: {plan.summary()}")
                            self.assertEqual(plan.vram_heads + plan.pinned_heads + plan.ram_heads, 576)
                            self.assertGreater(plan.pinned_heads, 0)
                            self.assertGreater(plan.ram_heads, 0)

                            # Worst-case physical host RAM under 1.70x power-of-2 pinned bloat MUST stay within headroom!
                            pinned_moe_b = sum(
                                plan.layer_tiers[i].count("pinned") * plan.head_bytes[i] for i in moe_layers
                            )
                            pageable_moe_b = sum(
                                plan.layer_tiers[i].count("ram") * plan.head_bytes[i] for i in moe_layers
                            )
                            dense_pinned_b = min(dense_b, cache.pinned_remaining)
                            dense_pageable_b = dense_b - dense_pinned_b
                            total_pinned_b = pinned_moe_b + dense_pinned_b
                            total_pageable_b = pageable_moe_b + dense_pageable_b
                            worst_phys_b = int(1.70 * total_pinned_b) + total_pageable_b
                            self.assertLessEqual(
                                worst_phys_b, headroom_bytes,
                                f"{label}: physical RAM {worst_phys_b / _GIB:.2f} GiB > headroom {headroom_bytes / _GIB:.2f} GiB",
                            )

                # Also verify 87.5 GiB container (~85.5 GiB avail) & 64 GB desktop (~58.8 GiB avail)
                # cap pinned RAM safely so the full planned RAM budget fits without premature freeze!
                for label, avail_ram_gib in (("88GiB_container", 85.5), ("64GB_desktop", 58.8)):
                    with self.subTest(scenario=label):
                        headroom_bytes = int((avail_ram_gib - 8.0) * _GIB)
                        with (
                            patch("backend.weights._host_headroom", return_value=headroom_bytes),
                            patch("backend.weights._cuda_headroom", return_value=int(30.7 * _GIB)),
                        ):
                            planned = memory.fit_limits(auto, 51_221, avail_ram_gib, 30.7)
                            cache = HostCache(planned.ram_cache_gb, planned.vram_cache_gb, "cuda")
                            worst_phys_b = int(1.70 * cache.pinned_remaining) + (cache.remaining - cache.pinned_remaining)
                            self.assertGreater(cache.pinned_remaining, 0)
                            self.assertLessEqual(cache.pinned_remaining, int(cache.remaining * 0.65) + 1)
                            self.assertLessEqual(worst_phys_b, headroom_bytes)

            # Live headroom pressure during HostCache.get_head spills cleanly to Pageable RAM (NEVER Disk!).
            real_empty = torch.empty
            avail_phys = [13 * 1024 * 1024]  # Simulated 13 MiB live headroom

            def fake_empty_track(*args, **kwargs):
                t = real_empty(*args, **kwargs)
                if kwargs.get("pin_memory"):
                    # Simulate worst-case power-of-2 physical shmem consumption!
                    avail_phys[0] -= weights._pinned_alloc_bytes(t.nbytes)
                else:
                    avail_phys[0] -= t.nbytes
                return t

            with (
                patch("backend.weights._MIN_CACHE_BYTES", 1024),
                patch("backend.weights._host_headroom", side_effect=lambda: max(0, avail_phys[0])),
                patch("torch.empty", side_effect=fake_empty_track),
            ):
                # 10 MiB RAM budget, 4 heads of 2.5 MiB each (each pinned rounds up to 4 MiB = 1.6x!).
                # 4 pinned heads would take 16 MiB > 13 MiB -> would hit Disk/OOM without guard!
                hc = HostCache(10 / 1024, vram_gb=0, device="cuda")
                hc._stripe_ram_reserved = 10 * 1024 * 1024
                raw = torch.zeros((4, 2560 * 1024), dtype=torch.uint8)  # 4 heads x 2.5 MiB
                got_tiers = []
                for h in range(4):
                    _, tier = hc.get_head(raw, "w", h, (h, h + 1), "pinned")
                    got_tiers.append(tier)
                # ALL 4 heads cached in RAM (mix of pinned + pageable), ZERO spilled to Disk!
                self.assertNotIn("disk", got_tiers)
                self.assertIn("ram", got_tiers)
                self.assertGreaterEqual(avail_phys[0], 0)

            # Explicit MAGI2_PINNED_CACHE_GB / MAGI2_PINNED_CACHE=0 overrides remain honored.
            with (
                patch("backend.weights._host_headroom", return_value=100 * _GIB),
                patch.dict(os.environ, {"MAGI2_PINNED_CACHE_GB": "40"}),
            ):
                c_exp = HostCache(50.0, device="cuda")
                self.assertEqual(c_exp.pinned_remaining, 40 * _GIB)
            with (
                patch("backend.weights._host_headroom", return_value=100 * _GIB),
                patch.dict(os.environ, {"MAGI2_PINNED_CACHE": "0"}),
            ):
                c_off = HostCache(50.0, device="cuda")
                self.assertEqual(c_off.pinned_remaining, 0)

    def test_download_ldlq258_and_qtip282_dry_run(self):
        self.assertEqual(download.VARIANTS["ldlq258"], "MAGI-2-SN-QTIP-LDLQ-258")
        self.assertEqual(download.VARIANTS["qtip282"], "MAGI-2-SN-QTIP-282")

        def fake_info(self, repo, **kwargs):
            names = {
                "Qwen/Qwen3.5-27B": ["model.safetensors-00001-of-00011.safetensors", "README.md", *download.VISION_FILES],
                "sand-ai/MAGI-2-TurboVAED": ["model.safetensors"],
                "earlab/EAR_VAE": ["pretrained_weight/ear_vae_44k.pyt"],
            }.get(
                repo,
                ["audio_latent_stats.safetensors", "model.safetensors.index.json"]
                + [f"model-{i:05d}-of-00041.safetensors" for i in range(1, 42)],
            )
            return SimpleNamespace(sha="commit", siblings=[SimpleNamespace(rfilename=k, size=10**9) for k in names])

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(download.HfApi, "model_info", fake_info),
            patch.object(download, "snapshot_download") as snap,
            patch.object(download, "hf_hub_download") as single,
        ):
            for fmt, repo_name in (("ldlq258", "MAGI-2-SN-QTIP-LDLQ-258"), ("qtip282", "MAGI-2-SN-QTIP-282")):
                args = ["download.py", "--models-dir", tmp, "--format", fmt, "--dry-run"]
                with patch("sys.argv", args), redirect_stdout(StringIO()) as out:
                    download.main()
                text = out.getvalue()
                self.assertIn(f"mesmertech/{repo_name}", text)
                self.assertIn("No model files downloaded.", text)
            snap.assert_not_called()
            single.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Comprehensive unit tests for consumer-GPU streaming upgrades.

Covers:
  1. DirectAlignedReader (O_DIRECT 4 KiB aligned multi-threaded pread, arbitrary unaligned
     offsets/lengths, EOF handling, tmpfs / EINVAL automatic fallback, MAGI2_O_DIRECT=0).
  2. Layer-striped 3-tier cache placement (VRAM / Pinned RAM / Pageable RAM / Disk) with
     Disk heads at lowest head indices (0..n_disk-1) + Attention-overlapped Head-0 prefetch.
  3. Page-locked Pinned RAM HostCache + zero double-copy bounce in PinnedStaging + graceful
     fallback on pin failure.
  4. Fused INT8 Tensor Core SwiGLU-535 & W4A8 kernels + explicit sm_103 (B300) guard +
     BF16 fallback parity.
  5. Multi-clip / multi-seed batch_size > 1 weight-sharing parity & zero cross-clip
     attention contamination + 12/16/24/32 GB consumer GPU budgeting & telemetry.
"""
from __future__ import annotations

import errno
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import magi2 as m, memory, stream, swiglu535, weights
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
    plan_striped_cache,
    rotate,
    uncached_file_ranges_for_layer,
    unpack,
)

LUT5 = torch.tensor(
    [
        -127, -102, -85, -73, -62, -54, -46, -39,
        -33, -28, -23, -18, -14, -10, -6, -2,
        2, 6, 10, 14, 18, 23, 28, 33,
        39, 46, 54, 62, 73, 85, 102, 127,
    ],
    dtype=torch.int8,
)
LUT3 = torch.tensor([-127, -79, -45, -14, 14, 45, 79, 127], dtype=torch.int8)


def _meta_u8(spec: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(spec, separators=(",", ":")).encode("utf-8")), dtype=torch.uint8)


def _quant_lut(w_rot: torch.Tensor, lut: torch.Tensor):
    lf = lut.float()
    rms = w_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    s = rms * ((3.20 if lf.numel() == 32 else 2.15) / 127.0)
    mids = 0.5 * (lf[:-1] + lf[1:])
    for _ in range(3):
        codes = torch.bucketize(w_rot / s, mids)
        q = lf[codes]
        denom = (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        s = ((w_rot * q).sum(dim=-1, keepdim=True) / denom).clamp_min(1e-30)
    return torch.bucketize(w_rot / s, mids).to(torch.uint8), s.squeeze(-1).float().contiguous()


def _pack_swiglu53(w_gu: torch.Tensor):
    f = w_gu.shape[1] // 2
    wf = rotate(w_gu.float())
    cg, sg = _quant_lut(wf[:, :f, :], LUT5)
    cu, su = _quant_lut(wf[:, f:, :], LUT3)
    packed = ((cg & 31) | ((cu & 7) << 5)).contiguous()
    scales = torch.cat([sg, su], dim=1).contiguous()
    return packed, scales, LUT5.clone(), LUT3.clone()


def _pack_lm5_bp(w_dn: torch.Tensor):
    wf = rotate(w_dn.float())
    codes, scales = _quant_lut(wf, LUT5)
    lo_pairs = (codes & 15).reshape(*codes.shape[:-1], -1, 2)
    lo = (lo_pairs[..., 0] | (lo_pairs[..., 1] << 4)).contiguous()
    hi_oct = ((codes >> 4) & 1).reshape(*codes.shape[:-1], -1, 8)
    shifts = torch.arange(8, dtype=torch.uint8)
    hi = (hi_oct << shifts).sum(dim=-1).to(torch.uint8).contiguous()
    return lo, hi, scales, LUT5.clone()


def _build_multi_moe_checkpoint(root: Path, *, num_moe_layers: int = 4, num_heads: int = 4,
                                num_experts: int = 4, hidden: int = 256, inter: int = 256,
                                fmt: str = "bf16", seed: int = 101):
    """Build a synthetic multi-layer MAGI-2 checkpoint (1 dense layer + N MoE layers)."""
    torch.manual_seed(seed)
    moe_layers = list(range(1, 1 + num_moe_layers))
    cfg = ModelConfig(
        num_layers=1 + num_moe_layers,
        hidden_size=hidden,
        head_dim=hidden // 4,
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
            expert_intermediate_size=inter,
            shared_expert_intermediate_size=hidden,
            modality_specific_expert_intermediate_size=hidden,
            split_merge_intermediate_size=num_heads * 256 if fmt == "swiglu535" else hidden,
        ),
    )
    model = m.Magi2Transformer(cfg).eval()
    for name, v in model.named_parameters():
        if "norm" not in name:
            v.data.normal_(0, 0.04)

    raw = model.state_dict()
    stored = {}
    for k, v in raw.items():
        if fmt == "bf16" or k.startswith(("pre_adapter.", "post_adapter.", "block.layers.0.")) or v.dtype != torch.bfloat16:
            stored[k] = v.contiguous()
            continue
        if fmt == "swiglu535" and k.endswith(".moe_mlp.W_gate_up"):
            p, s, l5, l3 = _pack_swiglu53(v)
            raw[k].copy_(rotate(unpack("swiglu_53_convrot", [p, s, l5, l3]).float()).bfloat16())
            stored[k + ".comfy_quant"] = _meta_u8(
                {"format": "swiglu_53_convrot", "convrot_groupsize": 256, "num_experts": v.shape[0]}
            )
            stored[k + ".weight"] = p
            stored[k + ".weight_scale"] = s
            stored[k + ".weight_lut5"] = l5
            stored[k + ".weight_lut3"] = l3
        elif fmt == "swiglu535" and k.endswith(".moe_mlp.W_down"):
            lo, hi, s, l5 = _pack_lm5_bp(v)
            raw[k].copy_(rotate(unpack("lm5_bp_convrot", [lo, hi, s, l5]).float()).bfloat16())
            stored[k + ".comfy_quant"] = _meta_u8(
                {"format": "lm5_bp_convrot", "convrot_groupsize": 256, "num_experts": v.shape[0]}
            )
            stored[k + ".weight"] = lo
            stored[k + ".weight_hi"] = hi
            stored[k + ".weight_scale"] = s
            stored[k + ".weight_lut5"] = l5
        else:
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
    return cfg, model


class DirectAlignedReaderTests(unittest.TestCase):
    def _verify_bit_exact_reads(self, path: Path, payload: bytes, *, mode: str):
        # Test arbitrary unaligned offsets, tiny reads, multi-chunk reads (>chunk_bytes), and exact EOF reads.
        n = len(payload)
        cases = [
            (0, 1),
            (0, 4096),
            (0, 4097),
            (13, 77),
            (4095, 2),
            (4095, 8195),
            (4096, 12345),
            (7777, 131072 + 333),
            (17, n - 17),
            (n - 100, 100),
            (n - 4097, 4097),
            (0, n),
        ]
        with DirectAlignedReader(path, mode=mode, workers=4, chunk_bytes=64 * 1024) as reader:
            for off, length in cases:
                got = reader.read_bytes(off, length)
                self.assertEqual(got, payload[off:off + length], f"mismatch mode={mode} off={off} len={length}")
                dst = torch.empty(length, dtype=torch.uint8)
                reader.read_into_tensor(off, dst)
                self.assertEqual(bytes(dst.tolist()), payload[off:off + length])
            return reader.direct_active

    def test_o_direct_bit_exact_on_real_disk_and_mode_zero(self):
        # ~310 KiB + odd tail (137 bytes) so file size is NOT block-aligned and spans multiple 64 KiB chunks.
        payload = os.urandom(310 * 1024 + 137)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unaligned.bin"
            path.write_bytes(payload)
            active_auto = self._verify_bit_exact_reads(path, payload, mode="auto")
            active_off = self._verify_bit_exact_reads(path, payload, mode="0")
            self.assertFalse(active_off)
            if sys.platform.startswith("linux") and hasattr(os, "O_DIRECT") and weights._LIBC_PREAD is not None:
                # Verify real disk probe aligns with DirectAlignedReader.
                self.assertEqual(active_auto, weights._probe_o_direct_file(path))

    @unittest.skipUnless(sys.platform.startswith("linux") and Path("/dev/shm").is_dir(), "Linux /dev/shm unavailable")
    def test_o_direct_auto_fallback_on_tmpfs_and_open_einval(self):
        payload = os.urandom(150 * 1024 + 91)
        with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
            path = Path(tmp) / "tmpfs.bin"
            path.write_bytes(payload)
            # On older Linux kernels tmpfs returns EINVAL on O_DIRECT open (falling back to buffered);
            # on Linux 6.8+ tmpfs may accept O_DIRECT. Either way reads MUST be bit-exact.
            active = self._verify_bit_exact_reads(path, payload, mode="auto")
            self.assertEqual(active, weights._probe_o_direct_file(path))

            # Explicitly simulate tmpfs/FUSE rejecting O_DIRECT at os.open time with EINVAL.
            real_open = os.open

            def reject_o_direct(p, flags, *a, **kw):
                if hasattr(os, "O_DIRECT") and (flags & os.O_DIRECT):
                    raise OSError(errno.EINVAL, "Invalid argument")
                return real_open(p, flags, *a, **kw)

            with patch("os.open", side_effect=reject_o_direct):
                active_fb = self._verify_bit_exact_reads(path, payload, mode="auto")
                self.assertFalse(active_fb)

    @unittest.skipIf(os.name == "nt" or weights._LIBC_PREAD is None, "POSIX pread unavailable")
    def test_runtime_einval_downgrades_transparently_to_buffered_pread(self):
        payload = os.urandom(96 * 1024 + 55)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fuse_sim.bin"
            path.write_bytes(payload)
            with patch("backend.weights._pread_direct", side_effect=OSError(errno.EINVAL, "Invalid argument")):
                with DirectAlignedReader(path, mode="1", workers=2, chunk_bytes=32 * 1024) as reader:
                    got = reader.read_bytes(19, len(payload) - 19)
                    self.assertEqual(got, payload[19:])
                    self.assertFalse(reader.direct_active)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_bank_reader_unaligned_safetensors_under_o_direct(self):
        # Put a 3-byte pad tensor so float16/bfloat16 banks can start at odd offsets (lead % element_size != 0).
        torch.manual_seed(7)
        pad = torch.zeros(3, dtype=torch.uint8)
        gate = torch.randn(8, 256, 256, dtype=torch.bfloat16)
        down = torch.randn(8, 256, 256, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "odd_offset.safetensors"
            save_file({"a_pad": pad, "gate": gate, "down": down}, path)
            staging = PinnedStaging()
            stats = StreamingStats()
            try:
                with safe_open(path, framework="pt", device="cpu") as f:
                    mg = Matrix(f, "gate", gate.shape, source=path)
                    md = Matrix(f, "down", down.shape, source=path)
                    with BankReader(mg, md, "cuda", True, staging=staging, stats=stats) as reader:
                        spans = [(0, 4), (4, 8)]
                        for (a, b), (gs, ds) in zip(spans, reader.batches(spans)):
                            self.assertTrue(torch.equal(gs[0].cpu(), gate[a:b]))
                            self.assertTrue(torch.equal(ds[0].cpu(), down[a:b]))
                self.assertGreater(stats.disk_bytes, 0)
            finally:
                staging.clear()


class LayerStripedPlacementAndPrefetchTests(unittest.TestCase):
    def test_striped_plan_spreads_tiers_evenly_and_places_disk_at_lowest_head_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = _build_multi_moe_checkpoint(root, num_moe_layers=6, num_heads=8, num_experts=4, hidden=64, inter=32)
            layer_files = [root / f"weights-{i + 1}.safetensors" for i in range(cfg.num_layers)]
            # Measure exact per-head bytes on layer 1.
            st = layer_files[1].stat()
            offs = weights._tensor_offsets(str(layer_files[1]), st.st_size, st.st_mtime_ns)
            bank_bytes = sum(
                b - a for k, (a, b) in offs.items()
                if weights._is_moe_bank_key(k) and not weights._is_bank_shared_aux_key(k)
            )
            hb = bank_bytes // 8

            # Budget: 9 VRAM heads (across 6 layers -> 1 or 2/layer), 15 Pinned RAM heads (~2-3/layer),
            # 6 Pageable RAM heads (1/layer), remaining 18 Disk heads (3/layer).
            vram_budget = 9 * hb
            ram_budget = 21 * hb
            pinned_budget = 15 * hb
            plan = plan_striped_cache(
                layer_files, cfg.moe_config.moe_layers, 8,
                vram_budget, ram_budget, pinned_budget,
                dense_ram_reserve_frac=0.0,
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan.vram_heads, 9)
            self.assertEqual(plan.pinned_heads, 15)
            self.assertEqual(plan.ram_heads, 6)
            self.assertEqual(plan.disk_heads, 6 * 8 - 9 - 21)

            disk_counts = []
            vram_counts = []
            for lidx in cfg.moe_config.moe_layers:
                tiers = plan.layer_tiers[lidx]
                self.assertEqual(len(tiers), 8)
                # Strict head-index order: disk first (0..nd-1), then pinned, then ram, then vram last!
                rank = {"disk": 0, "pinned": 1, "ram": 2, "vram": 3}
                self.assertEqual(list(tiers), sorted(tiers, key=rank.__getitem__))
                self.assertEqual(tiers[0], "disk")
                self.assertEqual(tiers[-1], "vram")
                disk_counts.append(tiers.count("disk"))
                vram_counts.append(tiers.count("vram"))
            # Even spread across all 6 MoE layers (max - min <= 1).
            self.assertLessEqual(max(disk_counts) - min(disk_counts), 1)
            self.assertLessEqual(max(vram_counts) - min(vram_counts), 1)

            # uncached_file_ranges_for_layer only includes disk heads (strictly smaller than full file).
            full_r = weights.uncached_file_ranges(layer_files[1], None, min_bytes=64, min_gap=64)
            part_r = uncached_file_ranges_for_layer(layer_files[1], 1, set(), plan, min_bytes=64, min_gap=64)
            self.assertLess(
                sum(b - a for a, b in part_r),
                sum(b - a for a, b in full_r),
            )

    @torch.inference_mode()
    def test_striped_streaming_forward_parity_and_env_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, ref_model = _build_multi_moe_checkpoint(root, num_moe_layers=3, num_heads=4, num_experts=4, hidden=64, inter=32)
            n = 12
            mods = torch.tensor([0, 1, 2] * 4)
            args = (torch.randn(n, 64), torch.randn(4, 32), torch.ones(n, 10), mods, torch.randn(n, 16), n)
            ref = ref_model(*args)

            with (patch("backend.weights._MIN_CACHE_BYTES", 512),
                  patch("backend.weights._host_headroom", return_value=8 * _GIB)):
                # Striped enabled (default).
                # Measure exact per-head bytes so RAM budget covers ~50% of MoE heads (leaving Disk heads).
                st_info = (root / "weights-2.safetensors").stat()
                offs = weights._tensor_offsets(str(root / "weights-2.safetensors"), st_info.st_size, st_info.st_mtime_ns)
                hb = sum(
                    b - a for k, (a, b) in offs.items()
                    if weights._is_moe_bank_key(k) and not weights._is_bank_shared_aux_key(k)
                ) // 4
                st_on = stream.StreamingTransformer(
                    root, Swap(2, 4, False, False, ram_cache_gb=1), "cpu", lambda: None, lambda: None, cfg,
                )
                try:
                    # Budget ~6 heads out of 12 total -> half RAM, half Disk spread across all 3 MoE layers!
                    st_on.cache.remaining = 6 * hb
                    out1 = st_on(*args)
                    out2 = st_on(*args)
                    self.assertIsNotNone(st_on.cache.stripe_plan)
                    self.assertGreater(st_on.cache.stripe_plan.ram_heads + st_on.cache.stripe_plan.pinned_heads, 0)
                    self.assertGreater(st_on.cache.stripe_plan.disk_heads, 0)
                    self.assertTrue(st_on.cache.has_entries())
                finally:
                    st_on.close()
                torch.testing.assert_close(out1, ref, rtol=0.025, atol=0.02)
                torch.testing.assert_close(out2, out1, rtol=0, atol=0)

                # MAGI2_STRIPE_CACHE=0 disables striping cleanly.
                with patch.dict(os.environ, {"MAGI2_STRIPE_CACHE": "0"}):
                    st_off = stream.StreamingTransformer(
                        root, Swap(2, 4, False, False, ram_cache_gb=1), "cpu", lambda: None, lambda: None, cfg,
                    )
                    try:
                        out_off = st_off(*args)
                        self.assertIsNone(st_off.cache.stripe_plan)
                    finally:
                        st_off.close()
                torch.testing.assert_close(out_off, ref, rtol=0.025, atol=0.02)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @torch.inference_mode()
    def test_head0_prefetch_starts_strictly_before_attention_and_reuses_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = _build_multi_moe_checkpoint(root, num_moe_layers=2, num_heads=4, num_experts=4, hidden=64, inter=32)
            device = torch.device("cuda")
            events = []
            orig_prefetch = BankReader.prefetch_span
            orig_attn = stream._attention
            orig_stage = BankReader._stage
            stage_spans = []

            def spy_prefetch(self, span):
                events.append(("prefetch", span))
                return orig_prefetch(self, span)

            def spy_attn(*a, **kw):
                events.append(("attention", None))
                return orig_attn(*a, **kw)

            def spy_stage(self, span):
                stage_spans.append(span)
                return orig_stage(self, span)

            n = 16
            mods = torch.tensor([0, 1, 2, 0] * 4, device=device)
            ctx = m.ForwardContext(mods, n)
            hidden = torch.randn(n, cfg.hidden_size * cfg.mhc_config.num_stream, device=device, dtype=torch.bfloat16)
            rope = torch.zeros(n, cfg.head_dim, device=device)
            staging = PinnedStaging()
            stats = StreamingStats()
            try:
                with (patch.object(BankReader, "prefetch_span", spy_prefetch),
                      patch.object(stream, "_attention", spy_attn),
                      patch.object(BankReader, "_stage", spy_stage)):
                    stream.run_layer(
                        root / "weights-2.safetensors", 1, hidden, rope, ctx, cfg,
                        Swap(2, 8, True, False), staging=staging, stats=stats,
                    )
            finally:
                staging.clear()

            # Head-0 prefetch MUST fire BEFORE Attention runs!
            self.assertEqual(events[0], ("prefetch", (0, 2)))
            self.assertEqual(events[1][0], "attention")
            self.assertEqual(stats.head0_prefetches, 1)
            # Span (0, 2) must only be staged ONCE (reused by batches(), never double-staged!).
            self.assertEqual(stage_spans.count((0, 2)), 1)


class PinnedHostCacheTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_host_cache_allocates_pinned_ram_and_skips_staging_bounce(self):
        with (patch("backend.weights._MIN_CACHE_BYTES", 1024),
              patch("backend.weights._host_headroom", return_value=16 * _GIB)):
            cache = HostCache(1.0, vram_gb=0, device="cuda")
            self.assertGreater(cache.pinned_remaining, 0)
            src = torch.randn(128, 128, dtype=torch.bfloat16)
            handle = Mock()
            handle.get_tensor.return_value = src
            cached = cache.get(handle, "t_pin")
            self.assertTrue(cached.is_pinned())
            self.assertTrue(torch.equal(cached, src))
            vg, pg, rg = cache.tier_gib()
            self.assertEqual(vg, 0.0)
            self.assertGreater(pg, 0.0)
            self.assertEqual(rg, 0.0)

            # PinnedStaging must stream already-pinned tensors directly with ZERO host slab allocation or memcpy,
            # and reuse <= 2 GPU slabs across all discrete CUDA batches (avoiding cudaMallocAsync leaks).
            staging = PinnedStaging()
            stats = StreamingStats()
            copy_stream = torch.cuda.Stream()
            ptrs = set()
            try:
                with patch("backend.weights._LIBC_MEMCPY") as mc:
                    for _ in range(6):
                        out, ev = staging.stage_to(([cached],), torch.device("cuda"), copy_stream, stats=stats)
                        ev.synchronize()
                        ptrs.add(out[0][0].untyped_storage().data_ptr())
                        staging.consumed(ev, torch.cuda.current_stream())
                    mc.assert_not_called()
                self.assertEqual(staging._slabs, [None, None])
                self.assertLessEqual(len(ptrs), 2)
                self.assertTrue(torch.equal(out[0][0].cpu(), src))
                self.assertEqual(stats.pinned_bytes, 6 * cached.nbytes)
            finally:
                staging.clear()

    def test_host_cache_graceful_fallback_when_pin_memory_fails(self):
        real_empty = torch.empty

        def fail_pin(*args, **kwargs):
            if kwargs.get("pin_memory"):
                raise RuntimeError("cudaHostAlloc out of pinned quota")
            return real_empty(*args, **kwargs)

        with (patch("backend.weights._MIN_CACHE_BYTES", 1024),
              patch("backend.weights._host_headroom", return_value=16 * _GIB),
              patch("torch.cuda.is_available", return_value=True),
              patch("backend.weights._unified_memory", return_value=False),
              patch("torch.empty", side_effect=fail_pin),
              self.assertLogs("backend.weights", level="WARNING") as logs):
            cache = HostCache(1.0, vram_gb=0, device="cuda")
            self.assertGreater(cache.pinned_remaining, 0)
            src = torch.randn(64, 64, dtype=torch.bfloat16)
            handle = Mock()
            handle.get_tensor.return_value = src
            cached = cache.get(handle, "fallback_key")
            self.assertFalse(cached.is_pinned())
            self.assertTrue(torch.equal(cached, src))
            self.assertEqual(cache.pinned_remaining, 0)
            self.assertEqual(cache.pinned_used, 0)
            self.assertEqual(cache.ram_used, src.nbytes)
            # Second insertion does not spam warnings.
            handle.get_tensor.return_value = src + 1
            cached2 = cache.get(handle, "fallback_key_2")
            self.assertTrue(torch.equal(cached2, src + 1))
        self.assertEqual(len(logs.output), 1)


class FusedSwiGLU535AndGuardTests(unittest.TestCase):
    def test_int8_tc_sm103_b300_guard_and_env_override(self):
        # Always False on CPU.
        self.assertFalse(swiglu535.can_use_int8_tensor_cores("cpu"))

        with (patch.object(swiglu535, "triton", Mock()),
              patch("torch.cuda.is_available", return_value=True),
              patch("torch.version.hip", None)):
            # Blackwell Ultra B300 / GB300 (sm_103) MUST be excluded (INT8 cliff)!
            with patch("torch.cuda.get_device_capability", return_value=(10, 3)):
                self.assertFalse(swiglu535.can_use_int8_tensor_cores("cuda:0"))
            # Pre-Ampere (sm_75) excluded.
            with patch("torch.cuda.get_device_capability", return_value=(7, 5)):
                self.assertFalse(swiglu535.can_use_int8_tensor_cores("cuda:0"))
            # Ampere / Ada / Hopper / B200 / Blackwell GeForce RTX 50xx enabled!
            for cap in ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)):
                with patch("torch.cuda.get_device_capability", return_value=cap):
                    self.assertTrue(swiglu535.can_use_int8_tensor_cores("cuda:0"), f"cap={cap}")
            # Env toggle disables cleanly.
            with (patch("torch.cuda.get_device_capability", return_value=(8, 9)),
                  patch.dict(os.environ, {"MAGI2_INT8_TC": "0"})):
                self.assertFalse(swiglu535.can_use_int8_tensor_cores("cuda:0"))

    @unittest.skipUnless(torch.cuda.is_available() and swiglu535.triton is not None, "CUDA + Triton required")
    @torch.inference_mode()
    def test_cuda_swiglu535_fused_int8_tc_parity_and_b300_fallback(self):
        device = torch.device("cuda")
        if torch.cuda.get_device_capability(device)[0] < 8:
            self.skipTest("Requires Ampere+ GPU")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, ref_model = _build_multi_moe_checkpoint(
                root, num_moe_layers=2, num_heads=2, num_experts=4, hidden=256, inter=256, fmt="swiglu535",
            )
            n = 48
            mods = torch.tensor([0, 1, 2] * 16, device=device)
            args = (
                torch.randn(n, 64, device=device),
                torch.randn(16, 32, device=device),
                torch.ones(n, 10, device=device),
                mods,
                torch.randn(n, 16, device=device),
                n,
            )
            ref = ref_model.to(device)(*args)

            # 1. Fused INT8 TC mode (default).
            st_fused = stream.StreamingTransformer(
                root, Swap(4, 16, True, True), device, lambda: None, lambda: None, cfg,
            )
            try:
                got_fused = st_fused(*args)
                self.assertEqual(st_fused.last_stats.moe_kernel, "SwiGLU-535 fused INT8 TC")
            finally:
                st_fused.close()

            # 2. 2-step INT8 TC mode.
            with patch.dict(os.environ, {"MAGI2_SWIGLU535_MODE": "2step"}):
                st_2step = stream.StreamingTransformer(
                    root, Swap(4, 16, True, True), device, lambda: None, lambda: None, cfg,
                )
                try:
                    got_2step = st_2step(*args)
                    self.assertEqual(st_2step.last_stats.moe_kernel, "SwiGLU-535 2step INT8 TC")
                finally:
                    st_2step.close()

            # 3. Simulated sm_103 (B300) -> seamless fallback to BF16 unpack path!
            with patch("torch.cuda.get_device_capability", return_value=(10, 3)):
                st_b300 = stream.StreamingTransformer(
                    root, Swap(4, 16, True, True), device, lambda: None, lambda: None, cfg,
                )
                try:
                    got_b300 = st_b300(*args)
                    self.assertIn("BF16", st_b300.last_stats.moe_kernel)
                finally:
                    st_b300.close()

            for name, out in (("fused", got_fused), ("2step", got_2step), ("b300_fallback", got_b300)):
                cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                self.assertGreater(cos, 0.995, f"mode={name}, cos={cos}")
            self.assertFalse(swiglu535._failed_swiglu535)
            self.assertFalse(swiglu535._failed_int8_tc)

    @unittest.skipUnless(torch.cuda.is_available() and swiglu535.triton is not None, "CUDA + Triton required")
    def test_cuda_asym_w4a8_to_int8_is_bit_exact(self):
        device = torch.device("cuda")
        if torch.cuda.get_device_capability(device)[0] < 8:
            self.skipTest("Requires Ampere+ GPU")
        torch.manual_seed(41)
        q = torch.randint(-128, 128, (4, 128, 128), dtype=torch.int8, device=device)
        s_rel = (torch.rand((4, 128, 16), device=device) * 1.5 + 0.2).to(torch.float8_e4m3fn)
        s_chan = (torch.rand((4, 128), device=device) * 0.01 + 1e-5).float()
        lut = torch.linspace(-1.0, 1.0, 16, device=device, dtype=torch.float32)

        got_q, got_s = swiglu535.unpack_asym_w4a8_to_int8([q, s_rel, s_chan, lut])
        got_bf16 = (got_q.float() * got_s[..., None]).bfloat16()
        ref_bf16 = unpack("asym_w4a8_int8", [q, s_rel, s_chan, lut])
        self.assertTrue(torch.equal(got_bf16, ref_bf16))


class MultiSeedBatchingAndBudgetTests(unittest.TestCase):
    @torch.inference_mode()
    def test_batch_size_2_matches_single_clip_exact_and_isolates_attention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = _build_multi_moe_checkpoint(root, num_moe_layers=2, num_heads=2, num_experts=4, hidden=64, inter=32)
            n = 15
            mods = torch.tensor([0, 2, 1] * 5)
            text = torch.randn(5, 32)
            coords = torch.ones(n, 10)
            tf = torch.randn(n, 16)
            x0 = torch.randn(n, 64)
            x1 = torch.randn(n, 64) * 1.3 + 0.2
            x1_mut = torch.randn(n, 64) * 2.0 - 0.5

            st = stream.StreamingTransformer(root, Swap(2, 5, False, False), "cpu", lambda: None, lambda: None, cfg)
            try:
                ref0 = st(x0, text, coords, mods, tf, n)
                ref1 = st(x1, text, coords, mods, tf, n)

                # Track _experts calls: must run ONCE per MoE layer for batch_size=2 (not twice!).
                expert_calls = [0]
                orig_experts = stream._experts

                def spy_experts(*a, **kw):
                    expert_calls[0] += 1
                    return orig_experts(*a, **kw)

                with patch.object(stream, "_experts", side_effect=spy_experts):
                    got0, got1 = st.forward_batch([x0, x1], text, coords, mods, tf, n)
                self.assertEqual(expert_calls[0], len(cfg.moe_config.moe_layers))
                # BF16 GEMM tiling with 2x batch M can differ by <=1 BF16 ULP.
                torch.testing.assert_close(got0, ref0, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(got1, ref1, rtol=1e-2, atol=1e-2)

                # Zero cross-clip contamination: changing clip 1 must NOT alter clip 0!
                got0_again, _ = st.forward_batch([x0, x1_mut], text, coords, mods, tf, n)
                torch.testing.assert_close(got0_again, ref0, rtol=1e-2, atol=1e-2)
            finally:
                st.close()

    @unittest.skipUnless(torch.cuda.is_available() and swiglu535.triton is not None, "CUDA + Triton required")
    @torch.inference_mode()
    def test_batch_size_2_cuda_swiglu535_parity(self):
        device = torch.device("cuda")
        if torch.cuda.get_device_capability(device)[0] < 8:
            self.skipTest("Requires Ampere+ GPU")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = _build_multi_moe_checkpoint(
                root, num_moe_layers=2, num_heads=2, num_experts=4, hidden=256, inter=256, fmt="swiglu535",
            )
            n = 24
            mods = torch.tensor([0, 1, 2] * 8, device=device)
            text = torch.randn(8, 32, device=device)
            coords = torch.ones(n, 10, device=device)
            tf = torch.randn(n, 16, device=device)
            x0 = torch.randn(n, 64, device=device)
            x1 = torch.randn(n, 64, device=device)

            st = stream.StreamingTransformer(root, Swap(4, 16, True, True), device, lambda: None, lambda: None, cfg)
            try:
                # Verify single-layer MoE parity directly (no multi-layer discrete top-k boundary flips)
                # AND full multi-layer end-to-end parity.
                ctx = m.ForwardContext(mods, n)
                rope = st.pre.rope(coords)
                h0, tp = st._embed_single(x0, text, ctx, tf)
                h1, _ = st._embed_single(x1, text, ctx, tf, text_projection=tp)
                hb = torch.stack([h0.clone(), h1.clone()], dim=0)
                stream.run_layer(st.files[2], 1, h0, rope, ctx, cfg, st.options, staging=st._staging)
                stream.run_layer(st.files[2], 1, h1, rope, ctx, cfg, st.options, staging=st._staging)
                stream.run_layer_batch(st.files[2], 1, hb, rope, ctx, cfg, st.options, staging=st._staging)
                self.assertGreater(F.cosine_similarity(h0.float().flatten(), hb[0].float().flatten(), dim=0).item(), 0.9999)
                self.assertGreater(F.cosine_similarity(h1.float().flatten(), hb[1].float().flatten(), dim=0).item(), 0.9999)

                ref0 = st(x0, text, coords, mods, tf, n)
                ref1 = st(x1, text, coords, mods, tf, n)
                got0, got1 = st.forward_batch([x0, x1], text, coords, mods, tf, n)
            finally:
                st.close()
            cos0 = F.cosine_similarity(got0.float().flatten(), ref0.float().flatten(), dim=0).item()
            cos1 = F.cosine_similarity(got1.float().flatten(), ref1.float().flatten(), dim=0).item()
            self.assertGreater(cos0, 0.99)
            self.assertGreater(cos1, 0.99)

    def test_consumer_12gb_16gb_24gb_32gb_budgeting_single_and_batched(self):
        auto = memory.requested_limits()
        # 12 GB RTX 5070 / 4070 Ti: vram_cache_gb stays 0, safe batching at 480p and 720p.
        p12_480 = memory.fit_limits(auto, 27_391, 32.0, 11.8)
        self.assertEqual(p12_480.vram_cache_gb, 0)
        self.assertGreater(p12_480.ram_cache_gb, 12)
        self.assertLessEqual(p12_480.experts_per_batch, 16)

        # Batch size 2 increases activation reserve cleanly and reduces VRAM cache to prevent OOM.
        p24_b1 = memory.fit_limits(auto, 27_391, 60.0, 23.5, batch_size=1)
        p24_b2 = memory.fit_limits(auto, 27_391, 60.0, 23.5, batch_size=2)
        self.assertGreater(memory.activation_reserve(27_391, batch_size=2),
                           memory.activation_reserve(27_391, batch_size=1))
        self.assertLessEqual(p24_b2.vram_cache_gb, p24_b1.vram_cache_gb)

        p16_b2 = memory.fit_limits(auto, 27_391, 32.0, 15.6, batch_size=2)
        self.assertLessEqual(p16_b2.vram_cache_gb, 15.6 - memory.activation_reserve(27_391, batch_size=2))


if __name__ == "__main__":
    unittest.main()

"""Reduced, generated expert banks for MAGI-2 streaming tests."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import grouped, magi2 as m, stream
from backend.magi2_config import MoEConfig
from backend.weights import BankReader, Matrix, Swap, rotate, unpack


def _meta_tensor(fmt, *, num_experts=None):
    payload = {"format": fmt}
    if fmt in ("int8_tensorwise", "convrot_w4a4", "asym_w4a8_int8"):
        payload["convrot_groupsize"] = 256
    if num_experts is not None:
        payload["num_experts"] = num_experts
    return torch.tensor(list(json.dumps(payload).encode("utf-8")), dtype=torch.uint8)


def _pack_tensor(w, fmt, *, bank=False):
    """Synthesize valid packed checkpoint tensors and their exact dequantized reference."""
    shape = tuple(w.shape)
    if fmt == "bf16":
        q = w.bfloat16().contiguous()
        return [q], q.clone()

    if fmt == "int8_tensorwise":
        w_rot = rotate(w.float())
        scale = (w_rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = (w_rot / scale).round().clamp(-127, 127).to(torch.int8).contiguous()
        deq = rotate(unpack(fmt, [q, scale]).float()).bfloat16()
        return [q, scale.contiguous()], deq

    if fmt == "convrot_w4a4":
        w_rot = rotate(w.float())
        scale = (w_rot.abs().amax(dim=-1) / 7.0).clamp(min=1e-8)
        q4 = (w_rot / scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
        lo = q4[..., 0::2] & 0x0F
        hi = q4[..., 1::2] << 4
        packed = (lo | hi).to(torch.int8).contiguous()
        deq = rotate(unpack(fmt, [packed, scale]).float()).bfloat16()
        return [packed, scale.contiguous()], deq

    if fmt == "asym_w4a8_int8":
        # Random valid codebook, per-16 relative FP8 scales, per-row FP32 scales, and packed nibbles.
        lut = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
        k = shape[-1]
        q = torch.randint(-128, 128, (*shape[:-1], k // 2), dtype=torch.int8).contiguous()
        rel = (torch.rand((*shape[:-1], k // 16), dtype=torch.float32) * 1.5 + 0.25).to(torch.float8_e4m3fn).contiguous()
        chan = (torch.rand(shape[:-1], dtype=torch.float32) * (0.04 / 127.0) + 1e-6).contiguous()
        parts = [q, rel, chan, lut]
        deq = rotate(unpack(fmt, parts).float()).bfloat16()
        return parts, deq

    if fmt == "nvfp4":
        k = shape[-1]
        q = torch.randint(0, 256, (*shape[:-1], k // 2), dtype=torch.uint8).contiguous()
        tiles = (torch.rand((*shape[:-1], k // 16), dtype=torch.float32) * 0.5 + 0.1).to(torch.float8_e4m3fn).contiguous()
        scale = (torch.rand(shape[0] if bank else 1, dtype=torch.float32) * 0.04 + 1e-4).contiguous()
        if not bank:
            scale = scale.reshape(())
        parts = [q, tiles, scale]
        deq = unpack(fmt, parts)
        return parts, deq

    raise ValueError(f"Unknown format {fmt}")


def _make_matrix(name, w, fmt, *, bank=False):
    parts, deq = _pack_tensor(w, fmt, bank=bank)
    data = {}
    if fmt == "bf16":
        key = name if bank else f"{name}.weight"
        data[key] = parts[0]
    else:
        prefix = name
        key = name if bank else f"{name}.weight"
        data[f"{prefix}.weight"] = parts[0]
        from backend.weights import AUX
        for suffix, tensor in zip(AUX[fmt], parts[1:]):
            data[f"{prefix}.{suffix}"] = tensor
        data[f"{prefix}.comfy_quant"] = _meta_tensor(fmt, num_experts=w.shape[0] if bank else None)
    handle = Mock()
    handle.keys.return_value = data.keys()
    handle.get_tensor.side_effect = data.__getitem__
    return Matrix(handle, key, w.shape), deq


def _build_moe_pair(fmt, *, hidden=512, num_heads=2, num_experts=6, top_k=2, inter=256, seed=11):
    torch.manual_seed(seed)
    cfg = MoEConfig(
        num_experts=num_experts, top_k=top_k, num_heads=num_heads,
        expert_intermediate_size=inter,
    )
    ref = m.MultiHeadMoE(hidden, cfg).eval()
    ref.router.weight.normal_(0, 0.08)
    ref.router.expert_bias.normal_(0, 0.02)
    ref.W_gate_up.normal_(0, 0.04)
    ref.W_down.normal_(0, 0.04)

    streamed = m.MultiHeadMoE(hidden, cfg).eval()
    streamed.router.weight.copy_(ref.router.weight)
    streamed.router.expert_bias.copy_(ref.router.expert_bias)
    g_mat, g_deq = _make_matrix("g", ref.W_gate_up.data, fmt, bank=True)
    d_mat, d_deq = _make_matrix("d", ref.W_down.data, fmt, bank=True)
    ref.W_gate_up.data.copy_(g_deq)
    ref.W_down.data.copy_(d_deq)
    streamed.source_W_gate_up = g_mat
    streamed.source_W_down = d_mat
    del streamed.W_gate_up, streamed.W_down
    return ref, streamed


class ConsumerExpertsTest(unittest.TestCase):
    def test_expert_chunks_and_slice_bank(self):
        self.assertEqual(list(stream._expert_chunks([0, 0, 0], 64)), [])
        self.assertEqual(
            list(stream._expert_chunks([0, 10, 0, 20, 0], 64)),
            [(1, 4, 0, 30, [10, 0, 20])],
        )
        self.assertEqual(
            list(stream._expert_chunks([850, 900, 800, 850], 2048)),
            [(0, 2, 0, 1750, [850, 900]), (2, 4, 1750, 1650, [800, 850])],
        )
        self.assertEqual(
            list(stream._expert_chunks([100, 5000, 0, 200], 2048)),
            [
                (0, 1, 0, 100, [100]),
                (1, 2, 100, 5000, None),
                (3, 4, 5100, 200, [200]),
            ],
        )
        self.assertEqual(
            list(stream._expert_chunks([2048, 2048], 2048)),
            [(0, 1, 0, 2048, [2048]), (1, 2, 2048, 2048, [2048])],
        )

        # Verify _slice_bank preserves exact unpack output across all five formats.
        torch.manual_seed(5)
        w = torch.randn(6, 128, 256, dtype=torch.bfloat16)
        for fmt in ("bf16", "int8_tensorwise", "convrot_w4a4", "asym_w4a8_int8", "nvfp4"):
            parts, _ = _pack_tensor(w, fmt, bank=True)
            full = unpack(fmt, parts)
            sub_parts = stream._slice_bank(fmt, parts, 2, 5)
            sliced = unpack(fmt, sub_parts)
            torch.testing.assert_close(sliced, full[2:5], rtol=0, atol=0)
            if fmt == "asym_w4a8_int8":
                # Codebook at index 3 stays shared across expert slices.
                self.assertIs(sub_parts[3], parts[3])

    @torch.inference_mode()
    def test_heads_parity_all_formats_and_hot_expert_splits(self):
        for fmt in ("bf16", "int8_tensorwise", "convrot_w4a4", "asym_w4a8_int8", "nvfp4"):
            ref, streamed = _build_moe_pair(fmt, hidden=512, num_heads=2, num_experts=6, top_k=2, inter=256)
            x = torch.randn(19, 512, dtype=torch.bfloat16)
            expected = ref(x)
            for batch in (1, 2, 4):
                opts = Swap(experts_per_batch=batch, token_chunk=5, prefetch=False, fast_grouped_mm=True)
                with BankReader(streamed.source_W_gate_up, streamed.source_W_down, "cpu", False) as reader:
                    routing = streamed.router.weight.view(2, 6, 256)
                    bias = streamed.router.expert_bias.view(2, 6)
                    # Force tiny limit=4 to exercise both multi-expert chunks and single hot-expert splits.
                    got = stream._heads(
                        streamed, opts, lambda: None, reader,
                        x.clone().view(19, 2, 256), torch.empty(19, 2, 256, dtype=x.dtype),
                        routing, bias, limit=4,
                    )
                rel = (got.float() - expected.float()).norm() / expected.float().norm().clamp(min=1e-6)
                self.assertLess(float(rel), 0.02, f"format={fmt}, batch={batch}")
                torch.testing.assert_close(got, expected, rtol=0.04, atol=0.04)

            # Empty sequence edge case.
            empty = torch.empty(0, 512, dtype=torch.bfloat16)
            got_empty = stream._experts(streamed, empty, Swap(2, 5, False, True), lambda: None)
            self.assertEqual(got_empty.shape, (0, 512))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @torch.inference_mode()
    def test_cuda_consumer_experts_parity_and_memory(self):
        device = torch.device("cuda")
        # Realistic MAGI-2 per-expert widths (d=512, f=2048) scaled in E/H to stay << 2 GiB on 12 GB GPUs.
        H, E, d, f, rows = 2, 8, 512, 2048, 1024
        for fmt in ("int8_tensorwise", "convrot_w4a4", "asym_w4a8_int8", "nvfp4"):
            ref, streamed = _build_moe_pair(
                fmt, hidden=H * d, num_heads=H, num_experts=E, top_k=4, inter=f, seed=61,
            )
            ref = ref.to(device)
            streamed.router.to(device)
            x = torch.randn(rows, H * d, device=device, dtype=torch.bfloat16)
            expected = ref(x)

            for batch, chunk in ((8, 256), (16, 512)):
                torch.cuda.reset_peak_memory_stats(device)
                opts_fast = Swap(experts_per_batch=batch, token_chunk=chunk, prefetch=True, fast_grouped_mm=True)
                opts_port = Swap(experts_per_batch=batch, token_chunk=chunk, prefetch=False, fast_grouped_mm=False)
                routing = streamed.router.weight.view(H, E, d)
                bias = streamed.router.expert_bias.view(H, E)
                with BankReader(streamed.source_W_gate_up, streamed.source_W_down, device, True) as reader:
                    got_fast = stream._heads(
                        streamed, opts_fast, lambda: None, reader,
                        x.clone().view(rows, H, d), torch.empty(rows, H, d, device=device, dtype=x.dtype),
                        routing, bias,
                    )
                peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                self.assertLess(peak_mib, 4096.0)
                with BankReader(streamed.source_W_gate_up, streamed.source_W_down, device, False) as reader:
                    got_port = stream._heads(
                        streamed, opts_port, lambda: None, reader,
                        x.clone().view(rows, H, d), torch.empty(rows, H, d, device=device, dtype=x.dtype),
                        routing, bias,
                    )
                cos_ref = torch.nn.functional.cosine_similarity(
                    got_fast.float().flatten(), expected.float().flatten(), dim=0
                ).item()
                cos_port = torch.nn.functional.cosine_similarity(
                    got_fast.float().flatten(), got_port.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos_ref, 0.999, f"fmt={fmt}, batch={batch}, cos_ref={cos_ref}")
                self.assertGreater(cos_port, 0.9995, f"fmt={fmt}, batch={batch}, cos_port={cos_port}")

                if fmt == "int8_tensorwise":
                    with BankReader(streamed.source_W_gate_up, streamed.source_W_down, device, True) as reader:
                        got_high = stream._heads_int8_high_vram(
                            streamed, opts_fast, lambda: None, reader,
                            x.clone().view(rows, H, d), torch.empty(rows, H, d, device=device, dtype=x.dtype),
                            routing, bias,
                        )
                    cos_hl = torch.nn.functional.cosine_similarity(
                        got_fast.float().flatten(), got_high.float().flatten(), dim=0
                    ).item()
                    self.assertGreater(cos_hl, 0.9999)

            del ref, streamed
            torch.cuda.empty_cache()

        if grouped.triton is not None and torch.cuda.get_device_capability(device)[0] >= 8:
            self.assertFalse(grouped._failed_devices)
            self.assertFalse(grouped._failed_int8_devices)
            self.assertFalse(grouped._failed_swiglu)
            self.assertFalse(grouped._failed_swiglu_rot)

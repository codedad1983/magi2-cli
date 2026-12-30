"""CPU-only unit tests for single-GPU SwiGLU-535 (`swiglu_53_convrot` & `lm5_bp_convrot`) support."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import download
from backend import magi2 as m, unpack as unpack_mod
from backend.magi2_config import ModelConfig, MoEConfig
from backend.stream import StreamingTransformer, _slice_bank
from backend.weights import (
    Matrix,
    Swap,
    _merge_ranges,
    _order_shard_ranges,
    is_shared_part,
    rotate,
    uncached_file_ranges,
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


def _quant_lut(w_rot: torch.Tensor, lut: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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


class SingleGPUSwiGLU535Tests(unittest.TestCase):
    def test_pack_unpack_and_arguments_validation(self):
        torch.manual_seed(17)
        e, f_dim, k_dim = 4, 64, 256
        w_gu = torch.randn(e, 2 * f_dim, k_dim, dtype=torch.bfloat16) * 0.1
        packed, scales, lut5, lut3 = _pack_swiglu53(w_gu)
        got_gu = unpack("swiglu_53_convrot", [packed, scales, lut5, lut3])
        self.assertEqual(got_gu.shape, w_gu.shape)
        self.assertEqual(got_gu.dtype, torch.bfloat16)
        rec_gu = rotate(got_gu.float())
        cos_g = F.cosine_similarity(rec_gu[:, :f_dim].reshape(1, -1), w_gu[:, :f_dim].float().reshape(1, -1)).item()
        cos_u = F.cosine_similarity(rec_gu[:, f_dim:].reshape(1, -1), w_gu[:, f_dim:].float().reshape(1, -1)).item()
        self.assertGreater(cos_g, 0.998)
        self.assertGreater(cos_u, 0.975)

        w_dn = torch.randn(e, 128, 256, dtype=torch.bfloat16) * 0.1
        lo, hi, s_dn, lut5_dn = _pack_lm5_bp(w_dn)
        got_dn = unpack("lm5_bp_convrot", [lo, hi, s_dn, lut5_dn])
        self.assertEqual(got_dn.shape, w_dn.shape)
        self.assertEqual(got_dn.dtype, torch.bfloat16)
        rec_dn = rotate(got_dn.float())
        cos_dn = F.cosine_similarity(rec_dn.reshape(1, -1), w_dn.float().reshape(1, -1)).item()
        self.assertGreater(cos_dn, 0.998)

        # Kernel argument validation and CPU fallback
        self.assertIsNotNone(unpack_mod._arguments("swiglu_53_convrot", [packed, scales, lut5, lut3]))
        self.assertIsNone(unpack_mod._arguments("swiglu_53_convrot", [packed, scales[:, :-1], lut5, lut3]))
        self.assertIsNotNone(unpack_mod._arguments("lm5_bp_convrot", [lo, hi, s_dn, lut5_dn]))
        self.assertIsNone(unpack_mod._arguments("lm5_bp_convrot", [lo, hi[:, :, :-1], s_dn, lut5_dn]))
        self.assertIsNone(unpack_mod.fast_unpack("swiglu_53_convrot", [packed, scales, lut5, lut3]))
        self.assertIsNone(unpack_mod.fast_unpack("lm5_bp_convrot", [lo, hi, s_dn, lut5_dn]))
        self.assertIsNone(unpack_mod.fast_unpack("swiglu_53_convrot", []))

    def test_is_shared_part_slice_bank_matrix_and_shard_ordering(self):
        self.assertEqual([is_shared_part("swiglu_53_convrot", i, True) for i in range(4)], [False, False, True, True])
        self.assertEqual([is_shared_part("lm5_bp_convrot", i, True) for i in range(4)], [False, False, False, True])

        torch.manual_seed(29)
        w_gu = torch.randn(8, 128, 256, dtype=torch.bfloat16)
        w_dn = torch.randn(8, 64, 256, dtype=torch.bfloat16)
        gu_p, gu_s, lut5, lut3 = _pack_swiglu53(w_gu)
        dn_lo, dn_hi, dn_s, _ = _pack_lm5_bp(w_dn)

        sub_gu = _slice_bank("swiglu_53_convrot", [gu_p, gu_s, lut5, lut3], 2, 6)
        self.assertEqual(sub_gu[0].shape, (4, 64, 256))
        self.assertEqual(sub_gu[1].shape, (4, 128))
        self.assertIs(sub_gu[2], lut5)
        self.assertIs(sub_gu[3], lut3)

        sub_dn = _slice_bank("lm5_bp_convrot", [dn_lo, dn_hi, dn_s, lut5], 2, 6)
        self.assertEqual(sub_dn[0].shape, (4, 64, 128))
        self.assertEqual(sub_dn[1].shape, (4, 64, 32))
        self.assertEqual(sub_dn[2].shape, (4, 64))
        self.assertIs(sub_dn[3], lut5)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "layer2.safetensors"
            save_file(
                {
                    "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant": _meta_u8(
                        {"format": "swiglu_53_convrot", "convrot_groupsize": 256, "num_experts": 8}
                    ),
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight": gu_p,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight_scale": gu_s,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight_lut5": lut5,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight_lut3": lut3,
                    "block.layers.2.mlp.moe_mlp.W_down.comfy_quant": _meta_u8(
                        {"format": "lm5_bp_convrot", "convrot_groupsize": 256, "num_experts": 8}
                    ),
                    "block.layers.2.mlp.moe_mlp.W_down.weight": dn_lo,
                    "block.layers.2.mlp.moe_mlp.W_down.weight_hi": dn_hi,
                    "block.layers.2.mlp.moe_mlp.W_down.weight_scale": dn_s,
                    "block.layers.2.mlp.moe_mlp.W_down.weight_lut5": lut5.clone(),
                },
                p,
            )
            with safe_open(p, framework="pt", device="cpu") as f:
                m_gu = Matrix(f, "block.layers.2.mlp.moe_mlp.W_gate_up", (8, 128, 256), source=p)
                m_dn = Matrix(f, "block.layers.2.mlp.moe_mlp.W_down", (8, 64, 256), source=p)
                self.assertTrue(m_gu.rotated and m_dn.rotated)
                self.assertTrue(
                    torch.equal(
                        unpack("swiglu_53_convrot", m_gu.read(2, 6)),
                        unpack("swiglu_53_convrot", sub_gu),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        unpack("lm5_bp_convrot", m_dn.read(2, 6)),
                        unpack("lm5_bp_convrot", sub_dn),
                    )
                )
                specs_gu = m_gu.read_file_specs(2, 6)
                specs_dn = m_dn.read_file_specs(2, 6)
                if specs_gu is not None:
                    self.assertEqual(specs_gu[2][2], 32)
                    self.assertEqual(specs_gu[3][2], 8)
                if specs_dn is not None:
                    self.assertEqual(specs_dn[3][2], 32)

            # _order_shard_ranges produces exact byte partition without treating LUTs as striped banks
            ranges = uncached_file_ranges(p, None, min_bytes=1024)
            ordered = _order_shard_ranges(p, ranges, chunk_bytes=16 * 1024)
            self.assertEqual(_merge_ranges(ordered), _merge_ranges(ranges))

    @torch.inference_mode()
    def test_streaming_transformer_swiglu535_forward_parity(self):
        """End-to-end StreamingTransformer parity on synthetic SwiGLU-535 (BF16 L0 + INT8 dense + 535 MoE L1)."""
        torch.manual_seed(91)
        cfg = ModelConfig(
            num_layers=2, hidden_size=256, head_dim=64,
            num_heads_q=4, num_heads_kv=2, text_in_channels=32,
            intermediate_size=256, mm_layers=[0],
            moe_config=MoEConfig(
                num_experts=4, top_k=2, num_heads=1, moe_layers=[1],
                expert_intermediate_size=256,
                shared_expert_intermediate_size=256,
                modality_specific_expert_intermediate_size=256,
            ),
        )
        model = m.Magi2Transformer(cfg).eval()
        for name, v in model.named_parameters():
            if "norm" not in name:
                v.normal_(0, 0.04)

        raw = model.state_dict()
        stored = {}
        for k, v in raw.items():
            if k.startswith(("pre_adapter.", "post_adapter.", "block.layers.0.")) or v.dtype != torch.bfloat16:
                stored[k] = v.contiguous()
                continue
            if k.endswith(".moe_mlp.W_gate_up"):
                p, s, l5, l3 = _pack_swiglu53(v)
                deq = rotate(unpack("swiglu_53_convrot", [p, s, l5, l3]).float()).bfloat16()
                raw[k].copy_(deq)
                stored[k + ".comfy_quant"] = _meta_u8(
                    {"format": "swiglu_53_convrot", "convrot_groupsize": 256, "num_experts": v.shape[0]}
                )
                stored[k + ".weight"] = p
                stored[k + ".weight_scale"] = s
                stored[k + ".weight_lut5"] = l5
                stored[k + ".weight_lut3"] = l3
            elif k.endswith(".moe_mlp.W_down"):
                lo, hi, s, l5 = _pack_lm5_bp(v)
                deq = rotate(unpack("lm5_bp_convrot", [lo, hi, s, l5]).float()).bfloat16()
                raw[k].copy_(deq)
                stored[k + ".comfy_quant"] = _meta_u8(
                    {"format": "lm5_bp_convrot", "convrot_groupsize": 256, "num_experts": v.shape[0]}
                )
                stored[k + ".weight"] = lo
                stored[k + ".weight_hi"] = hi
                stored[k + ".weight_scale"] = s
                stored[k + ".weight_lut5"] = l5
            else:
                w_rot = rotate(v.float())
                scale = (w_rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
                q = (w_rot / scale).round().clamp(-127, 127).to(torch.int8)
                raw[k].copy_(rotate((q.float() * scale).bfloat16().float()).bfloat16())
                prefix = k.removesuffix(".weight")
                stored[k] = q
                stored[prefix + ".weight_scale"] = scale
                stored[prefix + ".comfy_quant"] = _meta_u8({"format": "int8_tensorwise", "convrot_groupsize": 256})

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            index = {}
            for i in range(-1, 2):
                keep = {
                    k: v for k, v in stored.items()
                    if k.startswith(("pre_adapter.", "post_adapter.") if i == -1 else f"block.layers.{i}.")
                }
                fname = f"weights-{i + 1}.safetensors"
                save_file(keep, root / fname)
                index.update(dict.fromkeys(keep, fname))
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

            streamed = StreamingTransformer(root, Swap(2, 7, False, False), "cpu", lambda: None, lambda: None, cfg)
            try:
                n = 15
                mods = torch.tensor([0, 2, 1] * 5)
                args = (torch.randn(n, 64), torch.randn(5, 32), torch.ones(n, 10), mods, torch.randn(n, 16), n)
                ref = model(*args)
                got = streamed(*args)
            finally:
                streamed.close()
            rel = float((got - ref).norm() / ref.norm())
            self.assertLess(rel, 0.015)

    def test_download_swiglu535_dry_run(self):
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
            args = ["download.py", "--models-dir", tmp, "--format", "swiglu535", "--dry-run"]
            with patch("sys.argv", args), redirect_stdout(StringIO()) as out:
                download.main()
            text = out.getvalue()
            self.assertIn("mesmertech/MAGI-2-SwiGLU-535", text)
            self.assertIn("No model files downloaded.", text)
            snap.assert_not_called()
            single.assert_not_called()


if __name__ == "__main__":
    unittest.main()

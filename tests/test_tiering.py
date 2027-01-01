"""Tests for the three-tier memory planner (stdlib unittest, no GPU needed)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cli_alisson import (  # noqa: E402
    GIB, Hardware, LayerInfo, MemoryPlan, ModelInventory, PlanRequest, estimate_tokens,
    latent_lengths, load_inventory, plan_memory, working_vram_gb,
)


def _inventory() -> ModelInventory:
    layers = [
        LayerInfo(0, dense_bytes=1 * GIB),
        LayerInfo(1, dense_bytes=1 * GIB),
    ]
    for i in range(2, 8):
        layers.append(LayerInfo(i, dense_bytes=int(0.25 * GIB), expert_bytes=2 * GIB))
    total = sum(l.total_bytes for l in layers) + int(0.5 * GIB)
    return ModelInventory(
        path="<synthetic>", total_bytes=total, layers=layers, other_bytes=int(0.5 * GIB),
        tensor_count=99, formats={"qtip_tcq_2bit": 6},
    )


def _hw(vram_total=16.0, vram_free=16.0, ram_total=64.0, ram_available=48.0) -> Hardware:
    return Hardware(
        gpu_name="synthetic GPU", cuda_available=True, vram_total_gb=vram_total, vram_free_gb=vram_free,
        ram_total_gb=ram_total, ram_available_gb=ram_available, disk_free_gb=300.0, model_root="<synthetic>",
    )


class TieringTests(unittest.TestCase):
    def test_latent_and_token_estimate_matches_observed_smoke_run(self):
        # 640x352 @ 12.5fps, 1s: 13 output frames, 4 video latents, 45 audio latents.
        self.assertEqual(latent_lengths(1.0, 12.5), (4, 45))
        prompt = 19
        # In the real run the sequence was 3584 tokens for a 19-token prompt.
        self.assertEqual(estimate_tokens(640, 352, 12.5, 1.0, prompt_tokens=prompt), 3584)
        self.assertAlmostEqual(working_vram_gb(3584), 3.5 + 3584 / 1000 * 0.21)

    def test_three_tiers_are_all_used_when_vram_and_ram_are_limited(self):
        inv = _inventory()
        req = PlanRequest(
            width=640, height=352, fps=12.5, seconds=1.0, steps=4,
            vram_cache_gb=11.0, ram_cache_gb=4.2,
        )
        plan = plan_memory(inv, _hw(), req)
        self.assertEqual(plan.vram_expert_layers, [2, 3])
        self.assertEqual(plan.ram_expert_layers, [4, 5])
        self.assertEqual(plan.nvme_expert_layers, [6, 7])
        self.assertEqual(plan.vram_dense_layers, [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(plan.ram_dense_layers == [])
        self.assertEqual(plan.bytes_by_tier["vram"], int(0.5 * GIB) + int(3.5 * GIB) + 4 * GIB)
        self.assertEqual(plan.bytes_by_tier["ram"], 4 * GIB)
        self.assertEqual(plan.bytes_by_tier["nvme"], 4 * GIB)
        self.assertEqual(plan.nvme_per_step_bytes, 4 * GIB)
        self.assertEqual(sum(plan.bytes_by_tier.values()), inv.total_bytes)
        self.assertFalse(plan.model_fits_ram_after_vram)

    def test_deep_ram_keeps_every_expert_off_nvme(self):
        inv = _inventory()
        req = PlanRequest(width=640, height=352, fps=12.5, seconds=1.0, steps=4, vram_cache_gb=11.0)
        plan = plan_memory(inv, _hw(ram_total=256.0, ram_available=240.0), req)
        self.assertEqual(plan.vram_expert_layers, [2, 3])
        self.assertEqual(plan.ram_expert_layers, [4, 5, 6, 7])
        self.assertEqual(plan.nvme_expert_layers, [])
        self.assertEqual(plan.nvme_per_step_bytes, 0)
        self.assertTrue(plan.model_fits_ram_after_vram)
        self.assertIn("全部权重可落入", "\n".join(plan.summary_lines()))

    def test_low_vram_streams_dense_layers_from_nvme(self):
        inv = _inventory()
        req = PlanRequest(width=640, height=352, fps=12.5, seconds=1.0, steps=2, vram_cache_gb=2.5, ram_cache_gb=0.0)
        plan = plan_memory(inv, _hw(), req)
        self.assertEqual(plan.vram_expert_layers, [])
        self.assertEqual(plan.vram_dense_layers, [0, 1, 2, 3])
        self.assertEqual(plan.nvme_dense_layers, [4, 5, 6, 7])
        self.assertEqual(plan.nvme_expert_layers, [2, 3, 4, 5, 6, 7])
        self.assertGreater(plan.nvme_per_step_bytes, 0)

    def test_vram_override_is_clamped_to_activation_safe_limit(self):
        inv = _inventory()
        req = PlanRequest(width=640, height=352, fps=12.5, seconds=1.0, steps=1, vram_cache_gb=999.0)
        plan = plan_memory(inv, _hw(vram_free=16.0), req)
        self.assertAlmostEqual(plan.vram_cache_max_gb, 16.0 - plan.working_vram_gb - 1.5, places=2)
        self.assertLessEqual(plan.vram_cache_gb, plan.vram_cache_max_gb)
        self.assertTrue(any("--vram-gb" in n for n in plan.notes))

    def test_ram_budget_reserves_system_headroom(self):
        inv = _inventory()
        req = PlanRequest(width=640, height=352, fps=12.5, seconds=1.0, steps=1, ram_cache_gb=9999.0)
        hw = _hw(vram_total=16.0, vram_free=16.0, ram_total=64.0, ram_available=48.0)
        plan = plan_memory(inv, hw, req)
        expected_max = 48.0 - max(20.0, 0.22 * 64.0)
        self.assertAlmostEqual(plan.ram_cache_max_gb, expected_max, places=2)
        self.assertLessEqual(plan.ram_cache_gb, plan.ram_cache_max_gb)
        self.assertTrue(any("--ram-gb" in n for n in plan.notes))

    def test_plan_json_roundtrip(self):
        import json

        inv = _inventory()
        plan = plan_memory(inv, _hw(), PlanRequest(width=640, height=352, seconds=1.0, steps=1))
        payload = json.loads(json.dumps(plan.to_dict(), ensure_ascii=False))
        self.assertEqual(payload["width"], 640)
        self.assertIn("vram_expert_layers", payload)
        self.assertEqual(payload["tokens"], plan.tokens)

    @unittest.skipUnless((ROOT / "models" / "magi-2" / "magi2_qtip_2bit.safetensors").is_file(), "real weights not present")
    def test_real_qtip_inventory(self):
        inv = load_inventory(ROOT / "models" / "magi-2" / "magi2_qtip_2bit.safetensors")
        self.assertEqual(len(inv.layers), 40)
        self.assertEqual(len(inv.expert_layers), 36)
        self.assertEqual(inv.formats.get("qtip_tcq_2bit"), 72)
        self.assertEqual(inv.formats.get("asym_w4a8_int8"), 304)
        self.assertAlmostEqual(inv.total_bytes / GIB, 127.84, places=1)
        self.assertAlmostEqual(inv.expert_bytes / GIB, 117.28, places=1)
        self.assertAlmostEqual(inv.dense_bytes / GIB, 10.07, places=1)
        self.assertEqual(inv.expert_layers[0], 2)
        self.assertEqual(inv.expert_layers[-1], 37)


if __name__ == "__main__":
    unittest.main()

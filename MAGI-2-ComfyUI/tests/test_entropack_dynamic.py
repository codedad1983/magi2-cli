"""Unit tests for Mamad-style dynamic per-step multi-tier EntroPack slab selection."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from safetensors.torch import save_file

import backend.entropack_ops as eo
from backend.entropack_dynamic import (
    DYNAMIC_FORMAT,
    DYNAMIC_MANIFEST_NAME,
    DynamicEntroPackSlabReader,
    is_dynamic_entropack_dir,
    select_slab_tiers,
)


def test_select_slab_tiers_promotes_hot_slabs_within_budget() -> None:
    masses = [100.0, 10.0, 1.0, 0.05]
    tiers = [1.0, 2.2, 3.4, 8.0]
    chosen = select_slab_tiers(masses, tiers, target_avg_bpp=3.0)
    # Highest mass slab gets highest precision, lowest mass stays at 1.0b, average <= budget
    assert chosen[0] >= chosen[1] >= chosen[2] >= chosen[3]
    assert chosen[0] >= 2
    assert chosen[3] == 0
    avg_bpp = sum(tiers[i] for i in chosen) / len(chosen)
    assert avg_bpp <= 3.0 + 1e-6


def test_dynamic_reader_discovery_and_runtime_selection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(eo, "_import_entropack", lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw))

    tier_dirs = []
    for tag, bpp, val in [("1b", 1.0, 1.0), ("2.2b", 2.2, 2.0), ("8b", 8.0, 8.0)]:
        d = tmp_path / f"entropack_perexpert_{tag}_sharded"
        d.mkdir()
        shard = d / "model-00004-of-00041.safetensors"
        gu_p = "block.layers.2.mlp.moe_mlp.W_gate_up"
        dn_p = "block.layers.2.mlp.moe_mlp.W_down"
        tensors = {
            f"{gu_p}.ep_slab_000": torch.full((4,), int(val), dtype=torch.uint8),
            f"{gu_p}.ep_slab_001": torch.full((4,), int(val), dtype=torch.uint8),
            f"{dn_p}.ep_slab_000": torch.full((4,), int(val), dtype=torch.uint8),
            f"{dn_p}.ep_slab_001": torch.full((4,), int(val), dtype=torch.uint8),
        }
        save_file(tensors, str(shard), metadata={"entropack_meta": json.dumps({})})
        (d / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "format": "magi2_entropack_v1",
                        "target_bpp": bpp,
                        "non_moe_bpp": 8.0,
                        "chunk_experts": 2,
                        "per_expert_permuted": True,
                    },
                    "weight_map": {k: shard.name for k in tensors},
                }
            )
        )
        tier_dirs.append(d)

    dyn_dir = tmp_path / "entropack_dynamic_mix"
    dyn_dir.mkdir()
    (dyn_dir / DYNAMIC_MANIFEST_NAME).write_text(
        json.dumps(
            {
                "format": DYNAMIC_FORMAT,
                "target_avg_bpp": 4.5,
                "tiers": [f"../{d.name}" for d in reversed(tier_dirs)],  # intentionally unsorted
            }
        )
    )

    assert is_dynamic_entropack_dir(dyn_dir)
    assert eo.is_entropack_dir(dyn_dir)

    dyn = DynamicEntroPackSlabReader(dyn_dir, device="cpu", ram_cache_bytes=0, pin_memory=False, direct_io=False)
    assert dyn.tier_bpps == [1.0, 2.2, 8.0]
    assert dyn.chunk_experts == 2

    # Mock decode_slab_gpu to return tier marker value (1.0, 2.0, or 8.0) so we can verify
    # which tier was actually used for each slab!
    picked_by_slab: dict[int, float] = {}
    for r, marker in zip(dyn.readers, [1.0, 2.2, 8.0]):
        def _make_dec(m):
            def _dec(key, role):
                slab = int(key.rsplit("_", 1)[1])
                if role == "gu":
                    picked_by_slab[slab] = m
                    return torch.ones(2, 2, 1)
                return torch.full((2, 1, 1), m)
            return _dec
        r.decode_slab_gpu = _make_dec(marker)

    # 1 head, 4 experts (2 slabs of 2 experts):
    # Token 0 & 1 route heavily to slab 1 (expert 2, weight 0.95), lightly to slab 0 (expert 0, weight 0.05)
    ids = torch.tensor([[[2, 0], [2, 0]]])
    probs = torch.tensor([[[0.95, 0.05], [0.95, 0.05]]])
    inputs = [torch.tensor([[1.0], [1.0]])]
    out = dyn.run_layer_experts(2, inputs, probs, ids, [0], 0, 4, 2, lambda x: x[:, :1], 1)

    # Slab 1 (hot!) must be promoted to 8.0b, while slab 0 (cold!) stays at 1.0b!
    assert picked_by_slab[1] == 8.0
    assert picked_by_slab[0] == 1.0
    assert dyn.stats()["tier_picks"]["8b"] == 1
    assert dyn.stats()["tier_picks"]["1b"] == 1
    assert torch.isfinite(out).all()
    buf = torch.zeros(2, 1, 1, dtype=torch.bfloat16)  # the sampler always gives the place for the result
    assert dyn.run_layer_experts(2, inputs, probs, ids, [0], 0, 4, 2, lambda x: x[:, :1], 1, out_buf=buf) is buf
    assert torch.equal(buf, out.to(buf.dtype))
    dyn.close()


def test_dynamic_reader_rejects_mismatched_permutation(tmp_path: Path, monkeypatch) -> None:
    import pytest

    monkeypatch.setattr(eo, "_import_entropack", lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw))
    for name, perm in [("t1", True), ("t2", False)]:
        d = tmp_path / name
        d.mkdir()
        (d / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "format": "magi2_entropack_v1",
                        "target_bpp": 2.0,
                        "chunk_experts": 32,
                        "per_expert_permuted": perm,
                    },
                    "weight_map": {},
                }
            )
        )
    dyn_dir = tmp_path / "dyn_bad"
    dyn_dir.mkdir()
    (dyn_dir / DYNAMIC_MANIFEST_NAME).write_text(
        json.dumps({"format": DYNAMIC_FORMAT, "target_avg_bpp": 2.0, "tiers": ["../t1", "../t2"]})
    )
    with pytest.raises(ValueError, match="per_expert_permuted"):
        DynamicEntroPackSlabReader(dyn_dir, device="cpu", pin_memory=False)

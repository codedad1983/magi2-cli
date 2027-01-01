"""Unit tests for MAGI2EntroPackBuilder (zero torch import)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.entropack_builder import (  # noqa: E402
    FIXED_SHARDS,
    MOE_LAYERS,
    build_entropack_mix,
    layer_to_shard,
    parse_custom_recipe,
    plan_entropack_mix,
)


def test_edge_protected_budget_and_monotonic():
    p140 = plan_entropack_mix("Edge-Protected (Best Quality/GB)", budget_gb=140.0)
    p160 = plan_entropack_mix("Edge-Protected (Best Quality/GB)", budget_gb=160.0)
    p220 = plan_entropack_mix("Edge-Protected (Best Quality/GB)", budget_gb=220.0)

    assert p140.estimated_gb <= 140.0
    assert p160.estimated_gb <= 160.0
    assert p160.effective_bpp > p140.effective_bpp
    # Edge layers must be >= middle layers
    assert p160.layer_bpp[2] >= p160.layer_bpp[19]
    assert p160.layer_bpp[37] >= p160.layer_bpp[20]
    assert all(p220.layer_bpp[li] == 3.4 for li in MOE_LAYERS)
    assert len(p160.per_shard_tier) == 41


def test_balanced_uniform_and_auto():
    p_u = plan_entropack_mix("Balanced Uniform", budget_gb=155.0)
    assert set(p_u.layer_bpp.values()) == {2.3}
    assert p_u.suggested_folder_name() == "entropack_2.3b_sharded"

    p_auto = plan_entropack_mix("Auto (Fit My RAM)")
    assert len(p_auto.per_shard_tier) == 41
    assert p_auto.effective_bpp >= 1.7


def test_custom_recipe_parse_and_validation():
    m = parse_custom_recipe("2-6:3.4, 7-32:2.3, 33-37:3.4")
    assert all(m[i] == 3.4 for i in range(2, 7))
    assert all(m[i] == 2.3 for i in range(7, 33))
    assert all(m[i] == 3.4 for i in range(33, 38))
    p = plan_entropack_mix("Custom Layer Recipe", custom_recipe="2-5:3b, 34-37:3.4b")
    assert p.layer_bpp[2] == 3.0 and p.layer_bpp[37] == 3.4 and p.layer_bpp[20] == 2.3
    assert "entropack_mix_" in p.suggested_folder_name()

    try:
        parse_custom_recipe("1:3.4")
        raise AssertionError("Expected ValueError for non-MoE layer 1")
    except ValueError:
        pass


def test_build_entropack_mix_local_reuse_and_index():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Create minimal fake 2.3b and 3.4b source folders
        weight_map = {}
        for s in FIXED_SHARDS:
            weight_map[f"fixed.{s}"] = s
        for li in MOE_LAYERS:
            s = layer_to_shard(li)
            weight_map[f"block.layers.{li}.mlp.moe_mlp.W_gate_up.ep_slab_000"] = s

        for tag, bpp in (("2.3b", 2.3), ("3.4b", 3.4)):
            d = root / f"entropack_{tag}_sharded"
            d.mkdir(parents=True)
            for s in sorted(set(weight_map.values())):
                (d / s).write_bytes(f"{tag}:{s}".encode("utf-8"))
            (d / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {
                            "format": "magi2_entropack_v1",
                            "target_bpp": bpp,
                            "non_moe_bpp": 6.0,
                            "chunk_experts": 64,
                        },
                        "weight_map": weight_map,
                    }
                ),
                encoding="utf-8",
            )

        plan = plan_entropack_mix("Custom Layer Recipe", custom_recipe="2-6:3.4, 7-32:2.3, 33-37:3.4")
        out_dir = root / "entropack_mix_out"
        built = build_entropack_mix(plan, out_dir, local_source_root=root)
        assert built == out_dir.resolve()
        idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        meta = idx["metadata"]
        assert meta["format"] == "magi2_entropack_v1"
        assert meta["mixed_bpp"] is True
        assert meta["per_shard_tier"][layer_to_shard(2)] == "3.4b"
        assert meta["per_shard_tier"][layer_to_shard(20)] == "2.3b"
        assert meta["per_shard_tier"][layer_to_shard(37)] == "3.4b"
        assert (out_dir / layer_to_shard(2)).read_bytes().startswith(b"3.4b:")
        assert (out_dir / layer_to_shard(20)).read_bytes().startswith(b"2.3b:")


def test_builder_node_registered_and_preview():
    import importlib.util

    had_torch = "torch" in sys.modules
    spec = importlib.util.spec_from_file_location("magi2_ep_builder_pkg", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["magi2_ep_builder_pkg"] = mod
    spec.loader.exec_module(mod)
    assert not ("torch" in sys.modules and not had_torch)
    assert "MAGI2EntroPackBuilder" in mod.NODE_CLASS_MAPPINGS
    cls = mod.NODE_CLASS_MAPPINGS["MAGI2EntroPackBuilder"]
    assert cls.CATEGORY == "MAGI-2"
    path, summary, est_gb, eff_bpp = cls().build(
        strategy="Edge-Protected (Best Quality/GB)",
        budget_gb=160.0,
        download_now=False,
    )
    assert path and "PREVIEW" in summary
    assert 150.0 < est_gb <= 160.0
    assert 2.3 < eff_bpp < 3.4

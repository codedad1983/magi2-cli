"""Unit tests for MAGI2HardwareAdvisor (zero torch import + key hardware profiles)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_pkg():
    sys.path.insert(0, str(ROOT.parent))
    name = "magi2_w4a8_advisor_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    had_torch = "torch" in sys.modules
    mod = _load_pkg()
    torch_loaded = ("torch" in sys.modules) and not had_torch
    print(f"torch loaded on import?: {torch_loaded}")
    assert not torch_loaded, "Importing MAGI2HardwareAdvisor must stay lazy (zero torch import)."

    advisor = __import__(f"{mod.__name__}.backend.advisor", fromlist=["recommend_config", "GOALS", "MODEL_CHOICES"])
    rec_fn = advisor.recommend_config

    base = {
        "installed_models": [],
        "installed_loras": [],
        "has_qwen": True,
        "has_turbo_vae": True,
        "has_ear_vae": True,
        "disk_free_gb": 500.0,
    }

    # 1. 12 GB + 32 GB RAM (RTX 4070 -> Mamad Attention; older RTX 2080 Ti -> Flash H8 fallback)
    r12 = rec_fn({**base, "gpu_name": "RTX 4070", "vram_gb": 12.0, "ram_total_gb": 32.0})
    assert r12["vram_preset"] == "Auto (Detect GPU)"  # a fixed preset does not know the size of the video
    assert r12["ram_gb"] == 8.0
    assert r12["tile_size"] == -1
    assert r12["attention_backend"] == "Mamad Attention"
    r20 = rec_fn({**base, "gpu_name": "RTX 2080 Ti", "vram_gb": 11.0, "ram_total_gb": 32.0})
    assert r20["attention_backend"] == "Flash H8"

    # 2. RTX 3090 (24 GB) + 64 GB RAM (Balanced & 720p HD)
    r3090 = rec_fn({**base, "gpu_name": "RTX 3090", "vram_gb": 24.0, "ram_total_gb": 64.0}, goal="Balanced (Recommended)")
    assert r3090["vram_preset"] == "Auto (Detect GPU)"
    busy = rec_fn({"gpu_name": "RTX 4090", "vram_gb": 24.0, "ram_total_gb": 63.9, "ram_avail_gb": 31.4, "disk_free_gb": 500.0})
    assert busy["ram_gb"] == 19.0  # never more than what is free now
    assert r3090["ram_gb"] == 40.0
    assert r3090["quant_key"] == "qtip2"
    r3090_hd = rec_fn({**base, "gpu_name": "RTX 3090", "vram_gb": 24.0, "ram_total_gb": 64.0}, goal="720p HD (1280x720)")
    assert r3090_hd["width"] == 1280 and r3090_hd["height"] == 720
    assert r3090_hd["attention_backend"] == "Mamad Attention"
    assert r3090_hd["vram_preset"] == "Auto (Detect GPU)" and r3090_hd["tile_size"] == -1

    # 3. RTX 5090 (32 GB) + 128 GB RAM
    r5090 = rec_fn({**base, "gpu_name": "RTX 5090", "vram_gb": 32.0, "ram_total_gb": 128.0})
    assert r5090["vram_preset"] == "Auto (Detect GPU)"
    assert 90.0 <= r5090["ram_gb"] <= 105.0

    # A user's report: 896x512, 5 s with the 32 GB preset. The computation needs its room, the cache gets the rest.
    pipe = __import__(f"{mod.__name__}.backend.pipeline", fromlist=["cache_that_fits"])
    assert pipe.cache_that_fits(21.0, 30.0, 31400) + pipe.memory_needed(31400) <= 30.0

    # 4. 32 GB + 256 GB RAM (Zero SSD Streaming -> QTIP 2-bit, >= 160 GiB RAM, 0% SSD)
    r256 = rec_fn({**base, "gpu_name": "RTX 5090", "vram_gb": 32.0, "ram_total_gb": 256.0}, goal="Zero SSD Streaming (Max RAM)")
    assert r256["quant_key"] == "qtip2"
    assert r256["ram_gb"] >= 160.0
    assert r256["storage_short"] == "ALL_RAM"

    # 5. W4A8 warning on 256 GB RAM
    rw4 = rec_fn(
        {**base, "gpu_name": "RTX 5090", "vram_gb": 32.0, "ram_total_gb": 256.0},
        goal="Zero SSD Streaming (Max RAM)",
        model_choice="W4A8 int (~256 GB)",
    )
    assert any("W4A8" in w and "256" in w for w in rw4["warnings"])

    # The 1.5-Mix is never suggested on its own, even with little free disk space
    for goal in advisor.GOALS:
        low = rec_fn({**base, "vram_gb": 32.0, "ram_total_gb": 128.0, "disk_free_gb": 44.0,
                      "installed_models": ["qtip_2bit_sharded"]}, goal=goal)
        assert low["quant_key"] == "qtip2" and low["model_installed"]

    # 5b. Per-Expert EntroPack auto-detection & INT8 (Fast) recommendation on RTX 40/50 vs BF16 on RTX 3090
    rep50 = rec_fn(
        {**base, "gpu_name": "RTX 5090", "vram_gb": 32.0, "ram_total_gb": 128.0, "installed_models": ["entropack_perexpert_2.2b_sharded"]},
    )
    assert rep50["quant_key"] == "entropack_perexpert_2.2b" and rep50["model_installed"]
    assert rep50["attention_backend"] == "Mamad Attention"
    assert rep50["entropack_compute"] == "INT8 (Fast)"
    rep30 = rec_fn(
        {**base, "gpu_name": "RTX 3090", "vram_gb": 24.0, "ram_total_gb": 128.0, "installed_models": ["entropack_perexpert_2.2b_sharded"]},
    )
    assert rep30["attention_backend"] == "Mamad Attention"
    assert rep30["entropack_compute"] == "BF16 (Exact)"

    # 6. Direct node execution with overrides
    node = mod.NODE_CLASS_MAPPINGS["MAGI2HardwareAdvisor"]()
    swap, summary, tile_size, ram_gb, vram_cache_gb = node.advise(
        goal="Zero SSD Streaming (Max RAM)",
        model_choice="Auto (Recommend Best)",
        override_vram_gb=24.0,
        override_ram_gb=256.0,
    )
    assert swap.ram_cache_gb == ram_gb and ram_gb >= 160.0
    assert tile_size == -1 and swap.vram_preset == "Auto (Detect GPU)"
    assert "All in RAM" in summary
    assert swap.direct_io is True and swap.prefetch is True
    assert isinstance(vram_cache_gb, float)

    print("OK: test_hardware_advisor passed (all 6 checks)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

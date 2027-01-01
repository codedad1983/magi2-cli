"""The advisor never recommends Ternary by itself, on any PC."""
import pytest

from backend import advisor as A


@pytest.mark.parametrize("installed", [[], ["magi2_lf_non_moe_w6a8"]])
@pytest.mark.parametrize("vram", [8.0, 12.0, 16.0, 24.0, 32.0])
@pytest.mark.parametrize("ram", [16.0, 32.0, 64.0, 128.0, 256.0])
def test_never_by_itself(vram, ram, installed) -> None:
    for goal in A.GOALS:
        rec = A.recommend_config({"vram_gb": vram, "ram_total_gb": ram, "installed_models": installed}, goal)
        assert "Ternary" not in rec["quant_label"] and "ternary" not in rec["download_cmd"]


def test_it_can_still_be_chosen_and_says_what_is_better() -> None:
    rec = A.recommend_config({"vram_gb": 12.0, "ram_total_gb": 32.0}, model_choice="Ternary, low-end PC (~115 GB)")
    assert rec["quant_key"] == "lf-ternary" and any("QTIP-1.5-Mix" in w for w in rec["warnings"])

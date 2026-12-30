"""Offline sampler-to-step parity checks. Run with python tests/test_estimate_steps.py."""
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
pack = types.ModuleType("step_pack")
pack.__path__ = [str(ROOT)]
sys.modules[pack.__name__] = pack
from step_pack import nodes_estimate as N
from step_pack.engine import estimate as E

PC = dict(card="RTX 5090", card_free_gb=32., ram_free_gb=100., ssd_gb_s=10.)


def graph(name):
    return json.loads((ROOT / "workflows" / "api" / f"magi2_home_{name}_api.json").read_text())


def wish(g):
    with patch.object(N, "_tokens", return_value=126):
        return N._wish(N.find(g), {}, {})


def plan(clip):
    with patch.object(E.S, "free_ram_gb", return_value=100.):
        return E.estimate({"clip": clip, "pc": PC})["plan"]


def test_lora():
    g = graph("lora_8_steps")
    assert plan(wish(g))["bits"] == [2] * 8
    g["5"]["inputs"].update(first_step=4, last_step=5, skip_layers="0-1,39")
    with patch.object(N, "_lora", return_value=None) as header:
        clip = wish(g)
    assert header.call_args.args[-1] == (0, 1, 39)
    assert clip["loras"][0]["matrices"] == 148
    c = E.read_clip(clip)
    assert c.least == [1, 1, 1, 2, 2, 1, 1, 1]
    result = plan(clip)
    assert result["bits"] == [1, 1.58, 1.58, 2, 2, 1.58, 1.58, 1.58]
    assert [(r["first"], r["last"], r["loras"]) for r in result["spans"]] == [(1, 1, []), (2, 3, []), (4, 5, [1]), (6, 8, [])]
    assert ".safetensors" not in json.dumps(result) and "provisional" in result
    assert plan(dict(clip, bits="1.58*8"))["bits"] == [1.58] * 8
    assert plan(dict(clip, bits="1.58*8", min_bits=2))["bits"] == [2] * 8
    assert plan(dict(clip, bits="4*8", max_bits=2))["bits"] == [2] * 8
    assert plan(dict(clip, weights="qtip"))["bits"] == [2] * 8
    with patch.object(E.S, "free_ram_gb", return_value=100.):
        pc = E.read_pc(PC)[1]
    p = E.plan(c, pc)
    no_lora = E.read_clip(dict(clip, loras=0))
    assert [E.work(c, pc, p, i) > E.work(no_lora, pc, p, i) for i in range(8)] == [False, False, False, True, True, False, False, False]


def test_advanced():
    g = graph("30_seconds")
    rows = plan(wish(g))["spans"]
    assert [(r["first"], r["last"], r["width"], r["height"], r["attention"]) for r in rows] == [
        (1, 1, 640, 368, "full"), (2, 6, 960, 544, "mamad"), (7, 8, 1280, 720, "mamad")]
    sampler = g["6"]["inputs"]
    sampler.update(sampler_name="heun", cfg=3., video_shift=5., audio_shift=2.)
    clip = wish(g)
    assert clip["video_shift"] == 5 and clip["audio_shift"] == 2 and clip.get("cfg", 1) == 1
    result = plan(clip)
    assert result["bits"] == [1.58] * 15
    assert [(r["pass"], r["attention"]) for r in result["spans"][:2]] == [(1, "full"), (2, "mamad")]
    assert {r["width"] for r in result["spans"]} == {960, 1280}
    assert plan(dict(clip, bits="1*2+2*6"))["bits"] == [1] * 3 + [2] * 12
    g["15"] = dict(class_type="MAGI2HomeAttention", inputs=dict(method="full", model=sampler["model"]))
    sampler.update(model=["15", 0], sampler_name="euler", bits="auto", start_at_step=4, add_noise="disable")
    g["5"]["inputs"].update(first_step=4, last_step=5)
    result = plan(wish(g))
    assert [(r["first"], r["last"], r["loras"]) for r in result["spans"]] == [(5, 5, [1]), (6, 8, [])]
    assert all(r["attention"] == "full" and r["width"] == 1280 for r in result["spans"])


def test_custom():
    g = graph("custom_sampler")
    g["8"]["inputs"].update(scheduler="karras", steps=5)
    g["7"]["inputs"].update(sampler_name="heun")
    clip = wish(g)
    assert clip["scheduler"] == "karras" and clip["sampler"] == "heun"
    assert len(plan(clip)["bits"]) == 9 and "provisional" in plan(clip)
    assert all(r["attention"] == "full" for r in plan(dict(clip, attention=dict(method="spark", first_step=1), piece=8192))["spans"])


if __name__ == "__main__":
    test_lora()
    test_advanced()
    test_custom()
    print("ok   step plans")

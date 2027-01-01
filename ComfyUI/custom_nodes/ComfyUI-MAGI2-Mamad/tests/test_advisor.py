"""Estimate, full-size test and cancellation share one selected workflow. No CUDA needed."""
from unittest.mock import patch
from types import SimpleNamespace
import sys
import test_estimate_node as fixture
from magi2_pack.engine import probe, readiness

N, E = fixture.N, fixture.E
g = fixture.graph()
g["3"]["inputs"].update(width=896, height=512, fps=12.5, seconds=5., batch_size=1)
with patch.object(readiness, "check_files", return_value={"ready": False, "items": [], "max_bits": 2}):
    a = N.answer(g)
    assert a["now"]["fits"] and max(a["now"]["plan"]["bits"]) <= 2
    assert "required files" in N.sentence(a)
    assert a["now"]["probe_sizes"][0] == 17 * 56 * 32
    assert sum(a["now"]["probe_sizes"]) == a["now"]["plan"]["tokens"]
    assert a["now"]["step"]["number"] == 7 and a["now"]["step"]["expert_gb"] > 0
    assert not a["test_unavailable"]

key = "8" * 32
body = dict(graph=g, test_id=key, probe_sizes=[1, 2, 3])
assert N._test_full_size({"test_id": "no"})["status"] == "invalid"
assert N._test_full_size(dict(body, what_if={"clip": {"width": 640}}))["status"] == "limit"
with patch.object(N, "_queued", return_value=True):
    assert N._test_full_size(body)["status"] == "busy"


def interrupt(device, sizes, cancelled, busy):
    assert sizes == a["now"]["probe_sizes"] and not cancelled() and not busy()
    assert N._test_full_size(body)["status"] == "busy"
    assert N._cancel_full_size({"id": "0"*32})["status"] == "idle" and not cancelled()
    assert N._cancel_full_size({"id": key})["status"] == "cancelling" and cancelled()
    return dict(status="cancelled")


with patch.dict(sys.modules, {"comfy": SimpleNamespace(model_management=SimpleNamespace(get_torch_device=lambda: "cuda"))}):
    with patch.object(probe, "run", side_effect=interrupt):
        assert N._test_full_size(body)["status"] == "cancelled"
    assert N._cancel_full_size({"id": key})["status"] == "idle"
    with patch.object(probe, "run", return_value=dict(status="ok", seconds=3., tokens=30789, peak_gb=8)):
        assert "896 × 512" in N._test_full_size(body)["message"]

g["3"] = {"class_type": "LoadLatent", "inputs": {"latent": "first.latent"}}
a = N.answer(g)
real = dict(key=a["key"], width=640, height=368, latent_frames=17, clips=1, fps=12.5)
assert N.answer(g, real=real)["checked"]
g["3"]["inputs"]["latent"] = "other.latent"
assert not N.answer(g, real=real)["checked"] and N.answer(g, real=real)["test_unavailable"]

g = fixture.graph()
g["3"]["inputs"].update(width=640, height=368, fps=12.5, seconds=5., batch_size=1)
g["4"]["class_type"] = "MAGI2HomeGeneration"
g["5"] = g["4"]
g["6"] = {"class_type": "MAGI2HomeRunTogether", "inputs": {"generations.generation_1": ["4", 0], "generations.generation_2": ["5", 0]}}
for m in (1, 2):
    g["6"]["inputs"]["at_once"] = m
    r = N.answer(g)
    assert r["now"]["plan"]["clips_at_once"] == m and r["test_unavailable"]
print("ok   advisor integration")

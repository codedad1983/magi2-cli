"""Own mix of EntroPack sizes: the plans stay within the size, layers by hand, which files come and which are shared. No torch, no network. python tests/test_entropack_mix.py"""
import importlib, json, os, re, sys, tempfile, types
from pathlib import Path
from unittest.mock import MagicMock, patch
ROOT = Path(__file__).resolve().parent.parent
pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(ROOT)]; sys.modules["magi2_pack"] = pack
try: import torch
except ImportError: sys.modules["torch"] = MagicMock(); sys.modules["torch.nn"] = MagicMock(); sys.modules["torch.nn.functional"] = MagicMock()
home = Path(tempfile.mkdtemp()); models = home / "diffusion_models"; models.mkdir()
sys.modules["folder_paths"] = types.SimpleNamespace(models_dir=str(home), get_folder_paths=lambda kind: [str(home / kind)], get_filename_list=lambda kind: [], get_full_path=lambda *a: None, get_user_directory=lambda: str(home / "user"))
N = importlib.import_module("magi2_pack.nodes"); node = importlib.import_module("magi2_pack.mix_node"); M, D = node.M, node.download; N.FRESH = 0

# ---- the table: 41 parts of five sizes, as in the repository
assert M.rates() == ["1.7", "2", "2.3", "3", "3.4"]
for rate, gb in zip(M.rates(), (113.918, 131.292, 149.177, 189.785, 212.973)): assert round(M.total(dict.fromkeys(M.LAYERS, rate)) / 1e9, 3) == gb
assert all(re.fullmatch("[0-9a-f]{64}", sha) and size > 0 for some in [*M.table()["parts"].values(), M.table()["same"].values()] for size, sha in some)

# ---- plans
old = 0
for gb in range(100, 231):
    for way in (M.EDGES, M.EVEN):
        mix = M.plan(gb, way); assert list(mix) == list(range(2, 38)) and (M.total(mix) <= gb * 1e9 or gb < 114 and set(mix.values()) == {"1.7"}), gb
    size = M.total(M.plan(gb)); assert size >= old and (gb < 114 or gb > 213 or gb * 1e9 - size < 1.4e9), (gb, size); old = size
mix = M.plan(160); assert M.spans(mix) == "2: 3.4, 3-6: 3, 7-33: 2.3, 34-37: 3", M.spans(mix)
assert set(M.plan(400).values()) == {"3.4"} and M.name(M.plan(150, M.EVEN)) == "entropack_2.3b_parts"
mine = M.written("2-6:3.4, 33 - 37 = 3.4b; 20:3", 170); assert mine[2] == mine[6] == mine[33] == "3.4" and mine[20] == "3" and mine[7] == "2.3" and M.total(mine) <= 170e9
assert M.make(100, layers="2-37:3.4") == dict.fromkeys(M.LAYERS, "3.4")                                             # what is written counts, also above gb
for bad in ("2-6", "1:3", "2-40:3", "5:2.5", "x", "5:3..4"):
    try: M.written(bad, 160); raise AssertionError(bad)
    except ValueError as e: assert str(e).startswith("layers: "), e
    assert isinstance(node.MAGI2HomeEntroPackMix.VALIDATE_INPUTS(bad), str)
assert M.name(M.written("2:3", 160)) != M.name(M.written("37:3", 160))                                               # the same average, another mix
print("plans from 100 to 230 GB, layers by hand")

# ---- files. Made-up ones with the right size take no space
def put(folder, key, some):
    file = some[key]; Path(folder).mkdir(parents=True, exist_ok=True)
    with open(Path(folder) / file.name, "wb") as f: f.truncate(file.size)
value = "160.0|" + M.EDGES + "|"; some = M.files(mix); assert len(some) == 42 and list(some)[-1].endswith("/index") and sum(f.size for f in some.values()) - M.table()["index"][0] == M.total(mix)
assert D.link(some[f"{M.name(mix)}/4"], "https://x") == f"https://x/Alissonerdx/MAGI-2-ComfyUI/resolve/{M.table()['revision']}/entropack_{mix[2]}b_sharded/model-00004-of-00041.safetensors"
free = 10**12
with patch.object(D, "_disk", lambda f: (os.stat(home).st_dev, free)):
    plan, a = D.survey_extra("entropack", [value]); assert len(plan) == 42 and {f for _, f, _ in plan} == {str(models / M.name(mix))} and a["offer"] == f"EntroPack mix: {M.total(mix) / 1e9:.0f} GB, {M.bits(mix):.2f} bits" and not a["lack"]
    other, whole = models / "entropack_2.3b_sharded", M.files(dict.fromkeys(M.LAYERS, "2.3"))                         # this size is here in parts already
    for key in whole: put(other, key, whole)
    (other / M.INDEX).write_text(json.dumps({"metadata": {"format": "magi2_entropack_v1"}, "weight_map": {f"x{i}": f.name for i, f in enumerate(whole.values()) if f.name != M.INDEX}}))
    assert "entropack_2.3b_sharded" in N._found("experts")
    plan, a = D.survey_extra("entropack", [value]); apart = [n for n, rate in mix.items() if rate != "2.3"]; assert [f.name for f, *_ in plan] == [f"model-{n + 2:05}-of-00041.safetensors" for n in apart] + [M.INDEX]
    assert not (models / M.name(mix)).exists()                                                                       # looking changes nothing
    with patch.object(D, "Job") as job: D.start_extra("entropack", [value]); assert len(job.call_args[0][0]) == len(apart) + 1
    there = models / M.name(mix); assert len(list(there.iterdir())) == 41 - len(apart) and os.path.samefile(there / "model-00001-of-00041.safetensors", other / "model-00001-of-00041.safetensors")
    text = node.MAGI2HomeEntroPackMix().show(160.)["result"][0]; assert f"{len(apart) + 1} of 42 files are missing" in text and M.spans(mix) in text
    for key in list(some)[:-1]:
        if not (there / some[key].name).exists(): put(there, key, some)
    (there / M.INDEX).write_bytes((other / M.INDEX).read_bytes() + b" " * (M.table()["index"][0] - (other / M.INDEX).stat().st_size))
    assert not D.survey_extra("entropack", [value])[0] and "Choose it in 'Load Model'" in node.MAGI2HomeEntroPackMix().show(160.)["result"][0] and M.name(mix) in N._found("experts")
    with patch.object(os, "link", side_effect=OSError(1, "no links")):                                               # exFAT: then they are downloaded
        wide = "190.0|" + M.EDGES + "|2-3:2.3"; before = len(D.survey_extra("entropack", [wide])[0])
        with patch.object(D, "Job") as job: D._extra_jobs.clear(); D.start_extra("entropack", [wide]); assert len(job.call_args[0][0]) == 42 > before
    free = 10**9
    assert D.survey_extra("entropack", ["150|" + M.EVEN + "|2:3"])[1]["lack"] > 100e9
    assert not D.survey_extra("entropack", ["160|x|nonsense"])[0] and not D.survey_extra("entropack", [])[0]
print("ok")

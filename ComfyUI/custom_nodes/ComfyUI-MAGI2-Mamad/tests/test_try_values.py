"""Run with python3 tests/test_try_values.py. Without ComfyUI, torch and a card."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("try_values", ROOT / "engine/try_values.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
S = T.Setting


def wrong(f, *given):
    try:
        f(*given)
    except T.Wrong as e:
        return str(e)
    raise AssertionError("nothing wrong found")


# the text
assert T.read("0.4, 0.6,0.8", S("FLOAT")) == [.4, .6, .8] and T.read("1-4", S("INT")) == [1, 2, 3, 4] and T.read("4-1", S("INT")) == [4, 3, 2, 1]
assert T.read("0.2-0.8:0.2", S("FLOAT")) == [.2, .4, .6, .8] and T.read("-1, 1e-3", S("FLOAT")) == [-1, .001] and T.read("-2--1", S("INT")) == [-2, -1]
assert T.read("8, 12-16:2", S("INT")) == [8, 12, 14, 16] and T.read("18446744073709551615", S("INT")) == [18446744073709551615]
assert all(isinstance(x, int) for x in T.read("8.0, 1-3", S("INT"))) and T.read("on, off", S("BOOLEAN")) == [True, False]
menu = S("COMBO", ["euler", "euler_ancestral", "lcm", "loras/dmd2_v3.safetensors", "loras/dmd2_v4.safetensors"])
assert T.read("euler, LCM, v4", menu) == ["euler", "lcm", "loras/dmd2_v4.safetensors"] and T.read("all", menu) == menu.choices and T.read("dmd2_v3", menu) == [menu.choices[3]]
assert T.read("A dog, wet\nA cat, dry", S("STRING")) == ["A dog, wet", "A cat, dry"] and T.read("0,1; 0,1,2", S("STRING")) == ["0,1", "0,1,2"]
assert T.read("1, 2.5, word, 1-3, a-b", S(None)) == [1, 2.5, "word", 1, 2, 3, "a-b"]
assert T.read("834729384723984723-834729384723984726", S("INT")) == [834729384723984723 + i for i in range(4)]
assert "0.4-0.8:0.1" in wrong(T.read, "0.4-0.8", S("FLOAT")) and "0.4-0.8:0.1" in wrong(T.read, "0.4-0.8", S(None)) and T.read("0.4-0.8:0.1", S("FLOAT")) == [.4, .5, .6, .7, .8] and T.read("0.5-2.5", S("FLOAT")) == [.5, 1.5, 2.5]
assert "whole" in wrong(T.read, "1.5", S("INT")) and "can be" in wrong(T.read, "dmd2", menu) and "none of" in wrong(T.read, "heun", menu)
assert "Write" in wrong(T.read, " ", S("INT")) and "step" in wrong(T.read, "1-2:0", S("INT")) and "values" in wrong(T.read, "0-1e9", S("INT")) and "on or off" in wrong(T.read, "maybe", S("BOOLEAN"))

# one workflow, as ComfyUI gets it
KINDS = {("Lora", "strength_model"): S("FLOAT"), ("Lora2", "strength_model"): S("FLOAT"), ("Sampler", "steps"): S("INT"), ("Sampler", "seed"): S("INT"), ("Sampler", "sampler_name"): S("COMBO", ["euler", "lcm"]), ("Number", "value"): S("FLOAT")}
describe = lambda kind, name=None: kind in ("Save", T.KEEP) if name is None else KINDS.get((kind, name), S(None))
node = lambda kind, **inputs: {"class_type": kind, "inputs": inputs}


def flow(**more):
    return {"1": node("Load"), "2": node("Text", prompt="a dog"), "5": node("Lora", model=["1", 0], strength_model=.8),
            "8": node("Sampler", model=["5", 0], positive=["2", 0], steps=8, seed=42, sampler_name="euler"), "13": node("Decode", samples=["8", 0]),
            "14": node(T.COMPARE, **{"clips.clip_1": ["13", 0], "names": "", "layout": "auto", "fps": ["13", 2], "audio": ["13", 1]}), "15": node("Save", video=["14", 0], filename_prefix="video/MAGI-2"), **more}


def of(graph, kind):
    return {k: n for k, n in graph.items() if n["class_type"] == kind}


def shows(graph, at="14"):
    """[(name, id of the node that makes the clip)] as 'Compare Clips' gets them"""
    def of(link):
        n = graph[link[0]]
        if n["class_type"] != T.GATHER:
            return [link]
        return [(name if isinstance(name, str) else None, *x) if not isinstance(name, list) else x for i in range(1, T.AT_ONCE + 1) if f"clip_{i}" in n["inputs"] for name in [n["inputs"][f"name_{i}"]] for x in of(n["inputs"][f"clip_{i}"])]
    return [(x[0], x[1]) for x in of(graph[at]["inputs"]["clips.clip_1"])]


def whole(graph):                                                    # every wire leads somewhere, no 'Try Values' is left
    assert not of(graph, T.KIND)
    assert all(str(v[0]) in graph for n in graph.values() for v in n["inputs"].values() if T.linked(v))


g = flow()
assert T.expand(g, describe) == (g, [])
g["20"] = node(T.KIND, values="0.4, 0.6, 0.8")
assert T.expand(g, describe)[1] == []                                # not connected

g["5"]["inputs"]["strength_model"] = ["20", 0]
new, found = T.expand(g, describe)
whole(new)
assert [t.name for t in found] == ["strength_model"] and [len(of(new, k)) for k in ("Load", "Text", "Lora", "Sampler", "Decode", T.KEEP, T.COMPARE, "Save")] == [1, 1, 3, 3, 3, 3, 1, 1]
assert sorted(n["inputs"]["strength_model"] for n in of(new, "Lora").values()) == [.4, .6, .8] and g["5"]["inputs"]["strength_model"] == ["20", 0]
c = new["14"]["inputs"]
assert [x for x, _ in shows(new)] == ["strength_model 0.4", "strength_model 0.6", "strength_model 0.8"] and "audio" not in c and c["fps"] == 12.5 and "columns" not in c
assert c["names"] == [c["clips.clip_1"][0], 1]                       # the names come with the clips
for i, value in enumerate((.4, .6, .8)):                             # each name stands for its own clip, with its own sound
    keep = new[shows(new)[i][1]]["inputs"]
    at = keep["clip"][0]
    assert keep["audio"] == [at, 1] and keep["fps"] == [at, 2] and not keep["temporary"] and new[new[new[at]["inputs"]["samples"][0]]["inputs"]["model"][0]]["inputs"]["strength_model"] == value
assert new["15"]["inputs"]["filename_prefix"] == "video/MAGI-2" and T.base(at) == "13"

# a value more: the others keep their ids, so ComfyUI has them already
g["20"]["inputs"]["values"] = "0.4, 0.5, 0.6, 0.8"
assert set(of(new, "Sampler")) < set(of(T.expand(g, describe)[0], "Sampler"))

# two of them: a grid
g["20"]["inputs"]["values"] = "0.4, 0.6, 0.8"
g["21"] = node(T.KIND, values="euler, lcm")
g["8"]["inputs"]["sampler_name"] = ["21", 0]
new, found = T.expand(g, describe)
whole(new)
c = new["14"]["inputs"]
assert len(of(new, "Sampler")) == 6 and len(of(new, "Lora")) == 3 and new[c["columns"][0]]["inputs"]["across"] == 3 and new[c["columns"][0]]["inputs"]["wires"] == 6
assert [x for x, _ in shows(new)][:4] == ["strength_model 0.4 · sampler_name euler", "strength_model 0.6 · sampler_name euler", "strength_model 0.8 · sampler_name euler", "strength_model 0.4 · sampler_name lcm"]
g["20"]["inputs"]["place"] = "rows"
g["21"]["inputs"]["place"] = "columns"
new = T.expand(g, describe)[0]
assert new[new["14"]["inputs"]["columns"][0]]["inputs"]["across"] == 2 and shows(new)[1][0] == "sampler_name lcm · strength_model 0.4"

# names and columns of the user stay
g["14"]["inputs"].update(names="mine", columns=1)
c = T.expand(g, describe)[0]["14"]["inputs"]
assert c["names"] == "mine" and c["columns"] == 1

# a clip without a value beside them, and a save node of the user in the part that is copied
g = flow(**{"20": node(T.KIND, values="1-2"), "30": node("Other"), "31": node("Save", video=["13", 0], filename_prefix="mine")})
g["8"]["inputs"]["seed"] = ["20", 0]
g["14"]["inputs"]["clips.clip_2"] = ["30", 0]
new, _ = T.expand(g, describe)
whole(new)
assert [x for x, _ in shows(new)] == ["seed 1", "seed 2", "Clip 3"] and shows(new)[2][1] == "30"
assert sorted(n["inputs"]["filename_prefix"] for n in of(new, "Save").values()) == ["mine seed 1", "mine seed 2", "video/MAGI-2"] and all(n["inputs"]["temporary"] for n in of(new, T.KEEP).values())
assert len(T.targets(["31"], new)) == 2 and T.targets(["15"], new) == ["15"]

# more clips than slots
g = flow(**{"20": node(T.KIND, values="1-70")})
g["8"]["inputs"]["seed"] = ["20", 0]
new, _ = T.expand(g, describe)
whole(new)
assert len(of(new, T.GATHER)) == 4 and len(of(new, T.KEEP)) == 70 and [x for x, _ in shows(new)] == [f"seed {i}" for i in range(1, 71)]

# only the sound differs: the same pictures once for each
g = flow(**{"20": node(T.KIND, values="1, 2"), "40": node("Tone", strength=["20", 0]), "41": node("Pictures")})
g["14"]["inputs"].update({"clips.clip_1": ["41", 0], "audio": ["40", 0], "fps": 25.})
new, _ = T.expand(g, describe)
whole(new)
assert len(of(new, T.KEEP)) == len(of(new, "Tone")) == 2 and {tuple(n["inputs"]["clip"]) for n in of(new, T.KEEP).values()} == {("41", 0)} and len({n["inputs"]["audio"][0] for n in of(new, T.KEEP).values()}) == 2
assert [x for x, _ in shows(new)] == ["strength 1", "strength 2"] and all(n["inputs"]["fps"] == 25. for n in of(new, T.KEEP).values())

# too many: counted before anything is copied
g = flow(**{"20": node(T.KIND, values="1-10000"), "21": node(T.KIND, values="1-10000")})
g["8"]["inputs"].update(seed=["20", 0], steps=["21", 0])
assert "10,000 × 10,000" in wrong(T.expand, g, describe)

# without 'Compare Clips', inside a block, and two settings of the same name
g = {k: n for k, n in flow(**{"20": node(T.KIND, values="4, 8")}).items() if k != "14"}
g["12:8"] = g.pop("8")
g["12:8"]["inputs"]["steps"], g["13"]["inputs"]["samples"], g["15"]["inputs"]["video"] = ["20", 0], ["12:8", 0], ["13", 0]
new, _ = T.expand(g, describe)
whole(new)
assert sorted(n["inputs"]["filename_prefix"] for n in of(new, "Save").values()) == ["video/MAGI-2 steps 4", "video/MAGI-2 steps 8"] and {T.base(k) for k in of(new, "Sampler")} == {"12:8"}
g = flow(**{"6": node("Lora2", model=["5", 0], strength_model=["21", 0]), "20": node(T.KIND, values="1"), "21": node(T.KIND, values="2")})
g["5"]["inputs"]["strength_model"], g["8"]["inputs"]["model"] = ["20", 0], ["6", 0]
assert [t.name for t in T.expand(g, describe)[1]] == ["Lora2 strength_model", "Lora strength_model"]

# clips that take equally long are calculated once
g = flow(**{"20": node(T.KIND, values="1-3")})
g["8"]["inputs"]["seed"] = ["20", 0]
new, _ = T.expand(g, describe)
assert len({T.alike(new, ["1", "2", "5", k]) for k in of(new, "Sampler")}) == 1
assert T.file_name('a/b:c "d" · e.') == "a-b-c -d-, e"

# the node, with stand-ins for ComfyUI and the time estimate
import json, sys, types


class Fake:
    OUTPUT_NODE = False

    def __init__(self, output=False, **inputs):
        self.given, self.OUTPUT_NODE = inputs, output

    def INPUT_TYPES(self):
        return {"required": self.given}


sys.modules["nodes"] = types.SimpleNamespace(NODE_CLASS_MAPPINGS={
    "MAGI2HomeLoadLoRA": Fake(strength_model=("FLOAT", {})), "SaveVideo": Fake(True), T.KEEP: Fake(True), "PreviewAny": Fake(True),
    "MAGI2HomeKSampler": Fake(steps=("INT", {}), sampler_name=(["euler", "lcm"], {}), scheduler=("COMBO", {"options": ["simple", "beta"]}))})
for name, path in (("pack", ROOT), ("pack.engine", ROOT / "engine")):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = [str(path)]
from pack import try_node as N

assert N.describe("MAGI2HomeKSampler", "sampler_name") == ("COMBO", ["euler", "lcm"]) and N.describe("MAGI2HomeKSampler", "scheduler").choices == ["simple", "beta"]
assert N.describe("MAGI2HomeKSampler", "steps").kind == "INT" and N.describe("Unknown", "x").kind is None and N.describe("SaveVideo") and not N.describe("MAGI2HomeKSampler")
api = json.loads((ROOT / "workflows/api/magi2_home_try_values_api.json").read_text("utf-8"))
out = N.on_prompt({"prompt": api, "client_id": "a", "partial_execution_targets": ["10"]})
whole(out["prompt"])
assert out["client_id"] == "a" and out["partial_execution_targets"] == ["10"] and len(of(out["prompt"], "MAGI2HomeKSampler")) == 3 and T.KIND in {n["class_type"] for n in api.values()}
plain = {"prompt": {"1": node("Load")}}
assert N.on_prompt(plain) is plain and N.on_prompt({}) == {}
api["12"]["inputs"]["values"] = "strong"
assert N.on_prompt({"prompt": api})["prompt"] is api and "no number" in N.MAGI2HomeTryValues.VALIDATE_INPUTS("strong") and N.MAGI2HomeTryValues.VALIDATE_INPUTS("0.4") is True
api["12"]["inputs"]["values"] = "0.4, 0.6"
assert len(N.on_prompt({"prompt": api})["prompt"]) > len(api)

import threading
asked = []


def answer(graph, sampler):
    asked.append(sampler)
    return {"now": {"fits": True, "total_s": 240., "per_clip_s": 240.}}


def above(graph, at):
    return {at}.union(*(above(graph, str(v[0])) for v in graph[at]["inputs"].values() if T.linked(v)))


sys.modules["pack.nodes_estimate"] = sys.modules["pack"].nodes_estimate = types.SimpleNamespace(_lock=threading.Lock(), _above=above, answer=answer, _runs=lambda g, k: g[k]["class_type"] == "MAGI2HomeKSampler")
a = N.look({"graph": api, "me": "12"})
assert a["clips"] == 2 and a["seconds"] == 480 and a["tries"] == [{"name": "strength_model", "shown": ["0.4", "0.6"], "count": 2, "mine": True}] and len(asked) == 2
api["12"]["inputs"]["values"] = "1-5000"
a = N.look({"graph": api, "me": "12"})
assert a["clips"] == 5000 and a["seconds"] is None and len(asked) == 2 and a["tries"][0]["count"] == 5000 and len(a["tries"][0]["shown"]) == 9
api["12"]["inputs"]["values"] = "strong"
assert "no number" in N.look({"graph": api, "me": "12"})["error"] and N.look({"graph": {"1": node("Load")}, "me": "9"}) == {"tries": []}

# with two of them, only the one with the mistake is marked
two = json.loads(json.dumps(api))
two["21"] = node(T.KIND, values="8, 16")
two["6"]["inputs"]["steps"] = ["21", 0]
N.on_prompt({"prompt": two})
assert "no number" in N.MAGI2HomeTryValues.VALIDATE_INPUTS("strong") and N.MAGI2HomeTryValues.VALIDATE_INPUTS("8, 16") is True
assert N.look({"graph": two, "me": "21"})["error"].startswith("The other") and N.look({"graph": two, "me": "12"})["error"].startswith("strong")

# several clips on one wire are numbered, and stay in the row of their value
G = N.MAGI2HomeTryGather().gather
assert G([3], [2], clip_1=["a", "b"], name_1=["x"], clip_2=["c", "d"], name_2=["y"]) == (["a", "b", "c", "d"], ["x (1)", "x (2)", "y (1)", "y (2)"], 6)
assert G([3], [2], clip_1=["a"], name_1=["x"], clip_2=["c", "d"], name_2=["y", "z"]) == (["a", "c", "d"], ["x", "y", "z"], 0)

# a clip that was deleted is written again, once
import os, tempfile
_, path = tempfile.mkstemp()
K = N.MAGI2HomeTryKeep.IS_CHANGED
N._written["13~x"] = {path}
assert K(me="13~x", clip=None) == 0
os.remove(path)
assert K(me="13~x") == 1 and K(me="13~x") == 1

# ComfyUI takes nodes near an output first: each clip is written before the next begins
new, ready, done, order = out["prompt"], [], set(), []
behind = T.fed(new)
is_out = lambda k: N.describe(new[k]["class_type"])
while len(done) < len(new):
    ready = [k for k in new if k not in done and all(str(v[0]) in done for v in new[k]["inputs"].values() if T.linked(v))]
    near = lambda k: [b for b, _ in behind[k]]
    k = next((k for k in ready if is_out(k)), None) or next((k for k in ready if any(map(is_out, near(k)))), None) or next((k for k in ready if any(is_out(c) for b in near(k) for c in near(b))), ready[0])
    done.add(k)
    order.append(new[k]["class_type"])
steps = [k for k in order if k in ("MAGI2HomeKSampler", T.KEEP)]
assert steps == ["MAGI2HomeKSampler", T.KEEP] * 3, steps
print("all right")

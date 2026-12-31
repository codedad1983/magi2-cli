"""'Choose Quality': what Fast, Good and Best set, that the time estimate and the check of the files see the same, and the answer for the page. No card. python tests/test_preset.py"""
import copy, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_estimate_node import N, S, graph
import importlib
P, Q = importlib.import_module("magi2_pack.engine.preset"), importlib.import_module("magi2_pack.preset_node")
L = importlib.import_module("magi2_pack.engine.lora")
here = {P.LORA: "/x/" + P.LORA}
Q.nodes._loras = lambda: here
L.check, L._open = lambda path: None, lambda path: (None, {})
sys.modules.setdefault("folder_paths", types.SimpleNamespace(models_dir="/x", get_folder_paths=lambda kind: [], get_filename_list=lambda kind: [], folder_names_and_paths={}))


def fails(work, *words):
    try: work()
    except Exception as e: assert all(w in str(e) for w in words), e
    else: raise SystemExit("no error")


# ---- the choices: never fewer than 8 steps, Best has all 16 and no LoRA
assert list(P.CHOICES) == ["Fast", "Good", "Best"] and min(c["steps"] for c in P.CHOICES.values()) == 8
r = P.recipe
assert r("Fast") == dict(steps=8, lora=True, small=6, wants_vae=False) and r("Fast", vae=False) == dict(steps=8, lora=True, small=0, wants_vae=True) and r("Best") == dict(steps=16, lora=False, small=0, wants_vae=False)
assert r("Good", 12, 3)["steps"] == 12 and r("Good", 12, 3)["small"] == 3 and r("Fast", 4)["small"] == 3 and r("Fast", 0, 0)["small"] == 0
assert P.words(r("Fast")) == "8 steps with the LoRA, the first 6 at three quarters of the size." and P.words(r("Best")) == "16 steps without LoRA, all at full size." and "Connect vae" in P.words(r("Fast", vae=False))

# ---- the node: the same as 'Load LoRA' and 'Small Steps' by hand
node, vae, model = Q.MAGI2HomeQuality(), types.SimpleNamespace(latent_channels=48), {"loras": (), "small": ()}
by_hand = Q.nodes.MAGI2HomeLoadLoRA().load(model, P.LORA, .8, "0,1", 5)[0]
good, fast, best = (node.choose(model, q, vae) for q in ("Good", "Fast", "Best"))
assert good == (by_hand, 8) and best == (model, 16) and fast[1] == 8 and fast[0]["loras"] == by_hand["loras"] and [(c.steps, c.scale, c.vae) for c in fast[0]["small"]] == [(6, .75, vae)]
assert node.choose(model, "Fast") == (by_hand, 8) and node.choose(model, "Good", steps=10)[1] == 10
M, changed = importlib.import_module("magi2_pack.small_node"), Q.MAGI2HomeQuality.IS_CHANGED      # the network for the small steps was downloaded after a Run: only then, and only with small steps, it is made again
have, M._path = M._path, lambda name: None; assert not changed("Fast") and not changed("Good")
M._path = lambda name: "/x/" + name; assert changed("Fast", model=None, vae=None) and changed("Good", None, 3) and changed(None) and not changed("Good") and not changed("Best", 0, -1) and not changed("Fast", 0, 0)
v1, v2 = P.upscaler(1, 8), P.upscaler(6, 8); M._path = lambda name: name == v1 and "/x/" + name; before = [changed(None), changed("Fast", None), changed("Good", 0, None), changed("Fast")]
M._path = lambda name: "/x/" + name; assert all(a != b for a, b in zip(before, [changed(None), changed("Fast", None), changed("Good", 0, None), changed("Fast")])) and v1 != v2      # v1 was there, v2 came: also with a wire
seen = []; real, M.MAGI2HomeSmallSteps.set, takes, M._takes_detail = M.MAGI2HomeSmallSteps.set, lambda self, model, *a: seen.append(a) or (model,), M._takes_detail, lambda name: name != P.upscaler(1, 8) or v1 == v2
node.choose(model, "Fast", vae); node.choose(model, "Good", vae, small_steps=1); assert [a[1:] for a in seen] == [(6, .75, v2, P.detail(6, 8)), (1, .75, v1, 0.)]      # `detail` as in our examples
M.MAGI2HomeSmallSteps.set, M._takes_detail = real, takes; M._path = have
check = Q.MAGI2HomeQuality.VALIDATE_INPUTS
assert check("Good") is True and check("Other") is not True
here.clear()                                                          # without the LoRA only Best works
assert "Load Model" in check("Good") and "Load Model" in check("Fast") and check("Best") is True and node.choose(model, "Best") == (model, 16)
fails(lambda: node.choose(model, "Good"), P.LORA, "Download")
here["sub/" + P.LORA] = "/x/sub"; assert check("Good") is True and Q._installed(P.LORA) == "sub/" + P.LORA         # in another folder
here.clear(); here[P.LORA] = "/x/" + P.LORA


# ---- the time estimate sees the nodes that it stands for
def flow(quality, vae=True, **more):
    g = graph(_7={"class_type": P.KIND, "inputs": {"model": ["1", 0], "quality": quality, **more}}, _8={"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}})
    if vae: g["7"]["inputs"]["vae"] = ["8", 0]
    g["4"]["inputs"].update(model=["7", 0], steps=["7", 1]); return g


def hand(quality):
    g = graph(_8={"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}}); at = ["1", 0]
    if quality != "Best": g["5"] = {"class_type": "MAGI2HomeLoadLoRA", "inputs": {"model": at, "lora_name": P.LORA, "strength_model": .8, "skip_layers": "0,1", "first_step": 5}}; at = ["5", 0]
    if quality == "Fast": g["6"] = {"class_type": "MAGI2HomeSmallSteps", "inputs": {"model": at, "vae": ["8", 0], "small_steps": 6, "scale": .75, "upscaler": P.upscaler(6, 8)}}; at = ["6", 0]
    g["4"]["inputs"].update(model=at, steps=16 if quality == "Best" else 8); return g


for q in P.CHOICES:
    a, b = N.find(flow(q)), N.find(hand(q))
    assert (a["clip"], a["request"], a["also"], a["files"]) == (b["clip"], b["request"], b["also"], b["files"]), (q, a["request"], b["request"])
kept = flow("Fast"); before = copy.deepcopy(kept); N.find(kept); assert kept == before and P.plain(graph()) == graph()                                           # a workflow without the node stays as it is
assert not N.find(flow("Fast", vae=False))["request"].get("small")
two = flow("Best"); two["7"]["inputs"]["model"] = ["9", 0]; two["9"] = {"class_type": P.KIND, "inputs": {"model": ["1", 0], "quality": "Good"}}
assert N.find(two)["clip"]["steps"]["value"] == 16 and len(N.find(two)["request"]["loras"]) == 1                 # two in a row

# ---- the page
a = Q.times({"graph": flow("Good"), "me": "7"})
c = a["choices"]
assert a["sampler"] == "4" and a["chosen"] == "Good" and list(c) == list(P.CHOICES) and all(x["fits"] for x in c.values()) and c["Best"]["per_clip_s"] > c["Good"]["per_clip_s"] and a["lora"] is None and not a["advice"], a
for q in P.CHOICES: assert c[q]["per_clip_s"] == N.answer(hand(q))["now"]["per_clip_s"]
slow = flow("Fast"); slow["1"]["inputs"]["ssd_gb_s"] = 1.; slow["3"]["inputs"].update(width=640, height=368, batch_size=1)
assert "Take Good" in Q.times({"graph": slow, "me": "7"})["advice"]
typed = flow("Good"); typed["4"]["inputs"]["steps"] = 16; assert "Connect steps" in Q.times({"graph": typed, "me": "7"})["advice"]
alone = flow("Good"); del alone["4"]; assert Q.times({"graph": alone, "me": "7"})["sampler"] is None and Q.times({"graph": {}, "me": "7"})["error"]
here.clear(); assert Q.times({"graph": flow("Fast"), "me": "7"})["lora"] == P.LORA and Q.times({"graph": flow("Best"), "me": "7"})["lora"] is None
print("ok")

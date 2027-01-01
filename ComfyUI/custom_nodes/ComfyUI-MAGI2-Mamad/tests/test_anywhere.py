"""Files that stay on another drive: what a pasted path may look like, what lies there, the lists, a drive that doesn't answer. Made-up files, no torch, no ComfyUI. python tests/test_anywhere.py"""
import importlib, json, os, struct, sys, tempfile, threading, time, types
from pathlib import Path
from unittest.mock import MagicMock, patch
ROOT = Path(__file__).resolve().parent.parent
pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(ROOT)]; sys.modules["magi2_pack"] = pack
try: import torch
except ImportError: sys.modules["torch"] = MagicMock(); sys.modules["torch.nn"] = MagicMock(); sys.modules["torch.nn.functional"] = MagicMock()
home = Path(os.path.realpath(tempfile.mkdtemp())); far = home / "other drive"; far.mkdir()
OURS = {k: home / "models" / k for k in ("diffusion_models", "loras", "text_encoders", "vae", "latent_upscale_models")}
for p in OURS.values(): p.mkdir(parents=True)


def old(kind): return {"unet": "diffusion_models", "clip": "text_encoders"}.get(kind, kind)
def names(kind):
    kind = old(kind)
    if kind not in OURS: raise KeyError(kind)
    return sorted(str(p.relative_to(OURS[kind])) for p in OURS[kind].rglob("*") if p.is_file())


def full(kind, name): return next((str(p) for p in [OURS[old(kind)] / os.path.relpath(os.path.join("/", name), "/")] if p.is_file()), None) if old(kind) in OURS else None
def folders(kind):
    if kind not in OURS: raise KeyError(kind)
    return [str(OURS[kind])]
F = sys.modules["folder_paths"] = types.SimpleNamespace(models_dir=str(home / "models"), get_folder_paths=folders, get_filename_list=names, get_full_path=full, get_user_directory=lambda: str(home / "user"),
                                                        map_legacy=old)
N = importlib.import_module("magi2_pack.nodes"); A = N.anywhere
N.FRESH = 0


def write(path, tensors, notes=None, share=1.):
    head, at = {"__metadata__": notes} if notes else {}, 0
    for key in tensors:
        shape = tensors[key] if isinstance(tensors, dict) else [8]
        head[key] = dict(dtype="U8", shape=shape, data_offsets=[at, at + 8]); at += 8
    text = json.dumps(head).encode(); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(int(at * share)))
    return path


def says(text):
    try: got = A.add(str(text), N.listed)
    except A.Unusable as e: return str(e)
    raise AssertionError(got)


MOE, TRUNK = "block.layers.2.mlp.moe_mlp.W_gate_up.", ["block.layers.0.attention.linear_qkv.weight", "block.layers.2.mlp.shared_gate_up_proj.weight"]
KINDS = {"magi2_qtip_2bit.safetensors": ("experts", [MOE + "weight_s_rel", *TRUNK]), "my trunk.safetensors": ("trunk", TRUNK), "ref.safetensors": ("refiner", ["block.layers.0.attention.linear_qkv.weight", "block.layers.0.mlp.up_gate_proj.weight"]),
         "speed.safetensors": ("loras", ["diffusion_model.block.layers.0.attention.linear_qkv.lora_A.default.weight"]), "encoder.safetensors": ("text_encoders", {"model.language_model.embed_tokens.weight": [1000, 5120], "model.language_model.layers.61.input_layernorm.weight": [5120]}),
         "v.safetensors": ("vae", {"decoder.conv1.weight": [1024, 48, 3, 3, 3], "encoder.conv1.weight": [160, 12, 3, 3, 3]}), "wan2.2_latent_resizer_fp16.safetensors": ("latent_upscale_models", ["upscaler.resizer.conv_in.weight"])}

# ---- how a path is pasted
file = write(far / "my models" / "speed.safetensors", KINDS["speed.safetensors"][1])
for text in (f"{file}", f'"{file}"', f"'{file}'", f"  “{file}”\n", f"\u202a{file}", file.as_uri(), *([str(file).replace(" ", "\\ ")] if os.name != "nt" else []), str(file.parent) + "/../my models//speed.safetensors"):
    assert A.tidy(text) == str(file), (text, A.tidy(text))
with patch.dict(os.environ, HOME=str(home), USERPROFILE=str(home), MODELS=str(far)):
    assert A.tidy("~/x") == str(home / "x") and A.tidy("$MODELS/x") == str(far / "x")
assert "full path" in says("") and "is a link" in says("https://huggingface.co/x") and "not a full path" in says("models/x.safetensors")
if os.name != "nt": assert "path of Windows" in says(r'"D:\AI\magi2.safetensors"')
import ntpath
with patch.object(A.os, "name", "nt"), patch.object(A.os, "path", ntpath):          # what Windows' Explorer, Terminal and browsers give
    for text, path in (('"D:\\AI models\\x.safetensors"', "D:\\AI models\\x.safetensors"), ("D:", "D:\\"), ("D:/AI/x", "D:\\AI\\x"), ("file:///D:/AI%20models/x", "D:\\AI models\\x"), ("\\\\nas\\models\\x", "\\\\nas\\models\\x"),
                       ("file://nas/models/x", "\\\\nas\\models\\x"), ("& 'D:\\x y'", "D:\\x y"), ("\\\\?\\D:\\x", "\\\\?\\D:\\x")):
        assert A.tidy(text) == path, (text, A.tidy(text))
print("quotes, links, variables, Windows paths")

# ---- every kind, once, then in every list
A.join(); listed = F.get_filename_list; A.join(); assert F.get_filename_list is listed
for name, (kind, keys) in KINDS.items():
    path = write(far / "all" / name, keys); got = A.add(f'"{path}"', N.listed)
    assert [(x["kind"], x["name"], x["new"], x["problem"]) for x in got] == [(kind, name, True, "")], got
    assert not A.add(str(path), N.listed)[0]["new"] and sum(x["path"] == str(path) for x in A.noted()) == 1
    folder = A.KINDS[kind][1]
    assert name in F.get_filename_list(folder) and F.get_full_path(folder, name) == str(path), name
sound = far / "all" / "ear_vae_44k.pyt"; sound.touch(); A.add(str(sound), N.listed); assert N._part("ear_vae.pyt", "makes the sound") == sound
assert F.get_filename_list("unet") == F.get_filename_list("diffusion_models") and F.get_full_path("clip", "encoder.safetensors")
assert N._found("experts") == {"magi2_qtip_2bit.safetensors": far / "all" / "magi2_qtip_2bit.safetensors"} and list(N._found("trunk")) == ["my trunk.safetensors"]
assert N._texts() == ["encoder.safetensors"] and N._loras().get("speed.safetensors") == str(far / "all" / "speed.safetensors")
assert "speed.safetensors" in N.MAGI2HomeLoadLoRA.INPUT_TYPES()["required"]["lora_name"][0] and N.MAGI2HomeLoadLoRA.VALIDATE_INPUTS("speed.safetensors") is True
R = importlib.import_module("magi2_pack.refiner_node"); assert R._installed()["ref.safetensors"] == str(far / "all" / "ref.safetensors")
assert str(home) not in json.dumps([F.get_filename_list(k) for k in OURS])                                         # a workflow gets names, never a path
for bad in (str(file), "../../speed.safetensors", str(far / "all" / "v.safetensors")): assert F.get_full_path("loras", bad) is None and N._loras().get(bad) is None
try: F.get_filename_list("nothing"); raise AssertionError
except KeyError: pass
print("weights, trunk, refiner, LoRA, text encoder, VAE, sound and upscaler stand in the lists")

# ---- names
twin = write(far / "b" / "speed.safetensors", KINDS["speed.safetensors"][1]); assert A.add(str(twin), N.listed)[0]["name"] == os.path.join("b", "speed.safetensors")
plain = write(far / "my_style" / "adapter_model.safetensors", KINDS["speed.safetensors"][1]); assert A.add(str(plain), N.listed)[0]["name"] == os.path.join("my_style", "adapter_model.safetensors")
own = write(OURS["loras"] / "own.safetensors", KINDS["speed.safetensors"][1]); assert not A.add(str(own), N.listed)[0]["new"]              # in ComfyUI's list already
umlaut = write(far / "Künstler 模型" / "stil.safetensors", KINDS["speed.safetensors"][1]); A.add(str(umlaut), N.listed); assert F.get_full_path("loras", "stil.safetensors") == str(umlaut)

# ---- models in parts, by folder, index or part
def parts(folder, keys, n=3, lost=()):
    all_ = {key: f"model-{i % n + 1:05}-of-{n:05}.safetensors" for i, key in enumerate(keys)}
    for part in set(all_.values()): write(folder / part, [k for k, v in all_.items() if v == part])
    for part in lost: (folder / part).unlink()
    (folder / A.INDEX).write_text(json.dumps({"weight_map": all_}))
    return folder
big = parts(far / "in parts", [MOE + "weight_s_rel", *TRUNK])
for path in (big, big / A.INDEX, big / "model-00002-of-00003.safetensors", big.parent / "in parts" / ""):
    got = A.add(str(path), N.listed); assert [(x["kind"], x["name"]) for x in got] == [("experts", "in parts")], got
assert N._found("experts")["in parts"] == big and "in parts" not in F.get_filename_list("diffusion_models")          # no other loader can open a folder
cut = parts(far / "cut", [MOE + "weight_s_rel", *TRUNK], lost=["model-00002-of-00003.safetensors"]); assert A.add(str(cut), N.listed)[0]["problem"] == "1 of its 3 parts are missing, such as model-00002-of-00003.safetensors"
alone = write(far / "alone" / "model-00001-of-00041.safetensors", [MOE + "weight"]); assert "index.json is missing beside it" in says(alone)
planes = far / "planes"; planes.mkdir(); (planes / "planes.bin").touch(); (planes / "index.json").touch(); assert A.add(str(planes / "index.json"), N.listed)[0]["name"] == "planes"
one = write(far / "three" / "magi2_experts_1bit.safetensors", ["block.layers.2.mlp.moe_mlp.experts.codes_1bit"]); two = write(far / "three" / "magi2_experts_2bit.safetensors", ["block.layers.2.mlp.moe_mlp.experts.codes_2bit"])
assert A.add(str(two), N.listed)[0]["name"] == one.name; one.unlink(); assert "1 bit is missing" in says(two)

# ---- a folder of single files, and what lies there instead
got = A.add(str(far / "all"), N.listed); assert len(got) == 8 and not any(x["new"] for x in got)
other = far / "flux"; write(other / "flux.safetensors", ["double_blocks.0.img_attn.qkv.weight"]); write(other / "style.safetensors", ["lora_unet_x.lora_down.weight"]); (other / "old.ckpt").touch()
assert says(other) == f"Nothing for MAGI-2 in {other}. It holds files of other models: 2 .safetensors, 1 .ckpt."
assert says(other / "flux.safetensors") == "flux.safetensors is made for another model: its tensors have names like double_blocks.0.img_attn.qkv.weight." and "a LoRA for another model" in says(other / "style.safetensors")
assert "not a file that MAGI-2 can use" in says(other / "old.ckpt")
wan = write(other / "wan2.1.safetensors", {"decoder.conv1.weight": [384, 16, 3, 3, 3], "encoder.conv1.weight": [96, 3, 3, 3, 3]}); assert "another model" in says(wan)
assert says(far / "alll" / "x.safetensors").startswith(f"There is no alll in {far}. It holds all,"), says(far / "alll" / "x.safetensors")
(far / "empty").mkdir(); assert says(far / "empty") == f"Nothing for MAGI-2 in {far / 'empty'}. It holds no model files."
(far / "x.safetensors").write_bytes(b"123"); assert "not a complete safetensors file" in says(far / "x.safetensors")
(far / "x.safetensors.part").touch(); assert "not finished" in says(far / "x.safetensors.part")
half = write(far / "half.safetensors", KINDS["speed.safetensors"][1], share=.5); assert "unfinished" in A.add(str(half), N.listed)[0]["problem"]
print("folders, parts, and what lies there instead")

# ---- gone, back, removed, a broken note
file2 = far / "all" / "speed.safetensors"; file2.rename(far / "away"); assert "speed.safetensors" not in F.get_filename_list("loras") and next(x for x in A.listing() if x["name"] == "speed.safetensors")["state"] == "gone"
(far / "away").rename(file2); assert "speed.safetensors" in F.get_filename_list("loras") and not next(x for x in A.listing() if x["name"] == "speed.safetensors")["state"]
N.FRESH = 60; F.get_filename_list("loras"); late = write(far / "all" / "late.safetensors", KINDS["speed.safetensors"][1]); A.add(str(late), N.listed); assert "late.safetensors" in F.get_filename_list("loras")          # at once
A.remove("loras", "late.safetensors"); assert late.exists() and "late.safetensors" not in F.get_filename_list("loras"); N.FRESH = 0

# ---- a drive that doesn't answer holds up nothing
gate, real = threading.Event(), A.os.path.exists
def exists(path):
    if str(path).startswith(str(far)): gate.wait()
    return real(path)
N._known.clear()
with patch.object(A.os.path, "exists", exists):
    F.get_filename_list, F.get_full_path = names, full
    start = time.monotonic(); A.join(); assert time.monotonic() - start < .3
    N.FRESH = 60
    for inputs in (N.MAGI2HomeLoadModel.INPUT_TYPES, N.MAGI2HomeLoadLoRA.INPUT_TYPES, N.MAGI2HomeTextEncode.INPUT_TYPES, lambda: [F.get_filename_list(k) for k in OURS], lambda: R._installed()): inputs()
    took = time.monotonic() - start; assert took < 2.3, took
    assert F.get_filename_list("loras") == ["own.safetensors"] and "own.safetensors" in N._loras() and A.listing()[0]["state"] == "waiting"      # ComfyUI's own files are there
    gate.set(); [t.join() for t, _ in list(N._asked.values())]; assert "speed.safetensors" in F.get_filename_list("loras")                     # it woke up
N.FRESH = 0
gate.clear()
with patch.object(A, "PATIENCE", .3), patch.object(A, "look", lambda path: gate.wait()): assert "doesn't answer" in says(far / "x")
gate.set()
Path(A._note()).write_text("{broken"); assert A.noted() == [] and F.get_filename_list("loras") == ["own.safetensors"]; A.add(str(file), N.listed); assert len(A.noted()) == 1
print("gone and back, removed, a drive that doesn't answer")

# ---- the page's way
try: from aiohttp import web
except ImportError: web = None
if web:
    import asyncio
    way = {}
    server = types.SimpleNamespace(routes=types.SimpleNamespace(post=lambda at: lambda f: way.setdefault(at, f)))
    A.routes(server, N.listed, lambda *a: "")
    def post(body, **headers):
        async def read(): return body
        answer = asyncio.run(way["/magi2_home/anywhere"](types.SimpleNamespace(remote=headers.pop("remote", "127.0.0.1"), headers={"Host": "127.0.0.1:8188", **headers}, json=read)))
        return answer.status, json.loads(answer.body)
    code, said = post({"add": f'"{twin}"\n\n"{other}"'}); assert code == 200 and len(said["added"]) == len(said["errors"]) == 1 and len(said["files"]) == 2, said
    code, said = post({"remove": dict(kind="loras", name="speed.safetensors")}); assert code == 200 and len(said["files"]) == 1
    for who in (dict(remote="192.168.0.9"), {"Origin": "http://evil.example"}, {"X-Forwarded-For": "1.2.3.4"}, {"Sec-Fetch-Site": "cross-site"}):
        code, said = post({}, **who); assert code == 400 and "files" not in said and "download.py --add" in said["error"], who
    assert post([])[0] == 400
print("ok")

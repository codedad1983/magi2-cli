"""A missing VAE or sound decoder is told before the clip is computed, but only if our Decode hangs on this sampler. python tests/test_ready.py"""
import importlib, os, sys, tempfile, types
from pathlib import Path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pack = types.ModuleType("magi2_pack"); pack.__path__ = [ROOT]; sys.modules["magi2_pack"] = pack
home = Path(tempfile.mkdtemp()); (home / "vae").mkdir(); (home / "magi2").mkdir()
known = ["wan2.2_vae.safetensors"]
sys.modules["folder_paths"] = types.SimpleNamespace(models_dir=str(home), get_folder_paths=lambda kind: [str(home / kind)], get_filename_list=lambda kind: known, folder_names_and_paths={})
sys.modules["nodes"] = types.SimpleNamespace(VAELoader=types.SimpleNamespace(vae_list=lambda s: known))
P = importlib.import_module("magi2_pack.nodes")
P._roots = lambda: [home / "magi2"]


def graph(decoder="MAGI2HomeDecode", source="5", vae="wan2.2_vae.safetensors", loader="VAELoader"):
    return {"5": {"class_type": "MAGI2HomeKSampler", "inputs": {"seed": 1}}, "6": {"class_type": "MAGI2HomeKSampler", "inputs": {"seed": 2}},
            "7": {"class_type": "Reroute", "inputs": {"any": [source, 0]}}, "8": {"class_type": loader, "inputs": {"vae_name": vae}},
            "9": {"class_type": decoder, "inputs": {"samples": ["7", 0], "vae": ["8", 0]}}, "10": {"class_type": "PreviewAny", "inputs": {"source": ["5", 1]}}}


def told(*a, node="5", **k):
    try:
        P.look_ahead(graph(*a, **k), node)
    except FileNotFoundError as e:
        return str(e)


sound = told()
assert "ear_vae.pyt was not found" in sound and "https://" in sound and str(home / "magi2") in sound, sound
assert told(decoder="SomebodyElsesDecode") is None                    # another decoder runs as before
assert told(source="6") is None and told(source="6", node="6")       # only what hangs on this sampler
no_decoder = graph(); del no_decoder["9"]
for g in (no_decoder, None, {}): P.look_ahead(g, "5")
(home / "magi2" / "ear_vae.pyt").touch()
assert told() is None and told(node=5) is None
known.clear()
vae = told()
assert "wan2.2_vae.safetensors was not found. Press Download" in vae and "download it (1.4 GB) from https://" in vae and str(home / "vae") in vae, vae
assert told(loader="SomebodyElsesLoader") is None and told(decoder="SomebodyElsesDecode") is None
other = told(vae="mine.safetensors")
assert other.startswith("mine.safetensors was not found") and "wan2.2_vae.safetensors" in other, other
sys.modules["comfy"] = types.SimpleNamespace(model_management=None)
try: P.MAGI2HomeSampler.check_lazy_status(None, text="already encoded", node_id="5", graph=graph()); raise SystemExit("no error with an encoded text")
except FileNotFoundError: pass
source = open(os.path.join(ROOT, "engine", "official.py"), encoding="utf-8").read()
body = source[source.index("        if any(isinstance(v, (list, tuple))"):source.index("        return sampling_model(model, quality, bits, audio_shift, refs=ref_latents)")]          # the module itself needs a whole ComfyUI
used = lambda link: exec("if True:\n" + body, dict(vars(P), graph={"3": {"inputs": {"audio_vae": link}}, "4": {"inputs": {"model": ["1", 0]}}}, node_id="1", text_encoder="qwen3.5_27b_w4a8_int.safetensors", changed=lambda line: None))
used(["1", 2])                                                       # the file is there
(home / "magi2" / "ear_vae.pyt").unlink()
used(["1", 1]), used(["2", 2]), used("1")
try: used(["1", 2]); raise SystemExit("no error for the audio_vae")
except FileNotFoundError as e: assert "ear_vae.pyt was not found" in str(e)
print("a missing VAE or sound decoder is told before the clip; other decoders and workflows without one run as before")

# ---- 'Refiner' and 'Small Steps' say themselves which of their files are missing: engine/download.py offers these
D = importlib.import_module("magi2_pack.engine.download")
models = Path(tempfile.mkdtemp()); kinds = {kind: [models / kind, models / "second" / kind] for kind in ("diffusion_models", "loras", "latent_upscale_models")}


def listed(kind): return sorted({p.relative_to(root).as_posix() for root in kinds[kind] for p in root.rglob("*") if p.is_file()})
def full(kind, name): return next((str(root / name) for root in kinds[kind] if (root / name).is_file()), None)


vars(sys.modules["folder_paths"]).update(models_dir=str(models), get_folder_paths=lambda kind: [str(p) for p in kinds[kind]], get_filename_list=listed, get_full_path=full)
P._roots = lambda: [models / "magi2"]
R, S = importlib.import_module("magi2_pack.refiner_node"), importlib.import_module("magi2_pack.small_node")
int8, bf16, lora = (D.REFINER[key] for key in ("refiner_int8", "refiner_bf16", "refiner_lora"))


def put(path, file, share=1.):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f: f.truncate(int(file.size * share))      # takes no space
    return path


def fails(work, *words):
    try: work()
    except FileNotFoundError as e: assert all(w in str(e) for w in words) and str(e).count(". ") <= 1 and "http" not in str(e), e
    else: raise AssertionError("no error")


offer = lambda name, *values: [(f.name, folder) for f, folder, _ in D.survey_extra(name, list(values))[0]]
D._disk = lambda folder: (1, 10**13)
place = lambda file: (file.name, str(models / file.kind / file.sub) if file.sub else str(models / file.kind))
fails(lambda: R._model("auto"), int8.name, "Press Download in 'MAGI-2 Home Refiner'"); fails(R._lora, lora.name, "Press Download"); assert "Press Download" in R.MAGI2HomeRefiner.VALIDATE_INPUTS(["auto"])
assert offer("refiner", "auto") == offer("refiner") == [place(int8), place(lora)] and offer("refiner", "magi2_refiner/" + bf16.name) == [place(bf16), place(lora)]
half = put(models / "second/diffusion_models/mine" / int8.name, int8, .5); assert offer("refiner", "auto")[0] == (int8.name, str(half.parent))                  # cut off: replaced where it lies
fails(lambda: R._model("auto"), int8.name)
put(half, int8); assert offer("refiner", "auto") == offer("refiner", "magi2_refiner/" + int8.name) == [place(lora)] and R._model("magi2_refiner/" + int8.name) == R._model("auto") == str(half)       # in another place
fails(lambda: R._model("magi2_refiner/" + bf16.name), bf16.name, "Press Download"); fails(lambda: R._model("my_magi2_refiner.safetensors"), "Choose another file")
assert offer("refiner", "auto", bf16.name) == [place(bf16), place(lora)]
mine = put(models / "magi2/loras" / lora.sub / lora.name, lora); assert offer("refiner", "auto") == [] and R._lora() == str(mine) and R.MAGI2HomeRefiner.VALIDATE_INPUTS("auto") is True
mine.unlink(); fails(R._lora, lora.name)
other = put(models / "magi2_adapters" / lora.sub / lora.name, lora); assert offer("refiner", "auto") == [] and R._lora() == str(other)      # where the setup of darkshark's pack puts it, without that pack
kinds["magi2_adapters"] = [models / "elsewhere"]; far = put(models / "elsewhere" / lora.sub / lora.name, lora); assert R._lora() == str(far)      # and with it, on another drive
del kinds["magi2_adapters"]
own = put(models / "loras/refiner_mine/adapters.pt", lora, .1); assert list(R._loras())[-1] == "refiner_mine/adapters.pt" and R._lora() == str(other) and R._lora("refiner_mine\\adapters.pt") == R._lora("sub/refiner_mine/adapters.pt") == str(own)      # one of the user's
fails(lambda: R._lora("gone/adapters.pt"), "gone/adapters.pt", "Choose another LoRA"); assert "Choose another LoRA" in R.MAGI2HomeRefiner.VALIDATE_INPUTS("auto", "gone/adapters.pt"); own.unlink()
best = put(models / bf16.kind / bf16.sub / bf16.name, bf16); assert R._model("auto") == str(best) and offer("refiner", "auto", "magi2_refiner\\" + bf16.name) == []
best, new, old, net, lbh = (D.UPSCALER[f"upscaler_{key}"] for key in ("v4", "v3", "v2", "v1", "lbh")); first = [best.name, S.OWN, "pixels"]
assert S._upscalers() == first and offer("upscaler") == offer("upscaler", *first[1:], "", "x.safetensors") == [] and offer("upscaler", "pixels", best.name) == [place(best)] and offer("upscaler", lbh.name, net.name, best.name) == [place(best), place(net), place(lbh)]        # one to choose; a saved workflow still gets the older ones that it names
assert S._file("pixels") is None is S._file(None) and S.MAGI2HomeSmallSteps.VALIDATE_INPUTS(upscaler=net.name) is True; fails(lambda: S._file("x.safetensors"), "Choose another")
for one in (best, new, old, net, lbh):
    try: S._file(one.name); raise SystemExit("no error")
    except FileNotFoundError as e: assert one.name in str(e) and "Press Download in 'MAGI-2 Home Small Steps'" in str(e) and D.link(one) in str(e)
assert offer("upscaler", old.name, "detail:" + old.name) == [place(old), place(net)] and offer("upscaler", *("detail:" + n for n in ("pixels", S.OWN, "", net.name, lbh.name, "x.safetensors"))) == []       # `detail` mixes v1 in
G = importlib.import_module("magi2_pack.engine.settings")
other = put(models / "latent_upscale_models/other.safetensors", net, .1); assert offer("upscaler", "detail:other.safetensors") == []
U, real = importlib.import_module("magi2_pack.engine.upscale"), None; real, U.look = U.look, lambda path: ("between", ""); assert offer("upscaler", "detail:other.safetensors") == [place(net)]; U.look = real      # by its kind, not by its name
again = S.MAGI2HomeSmallSteps.IS_CHANGED; assert not again(detail=.3) and not again(detail=None)
file = put(models / "second/latent_upscale_models/lbh" / net.name, net); assert again(detail=.3) and again(detail=None) and not again(detail=0.) and not again()       # after the download, the next Run takes it
assert S._file(net.name) == S._file("lbh/" + net.name) == str(file) and offer("upscaler", net.name) == [] and S._upscalers() == [*first, "lbh/" + net.name, "other.safetensors"] and S._file("other.safetensors") == str(other)      # what is on this PC stands at the end
G.told(); assert S.first(net.name) == net.name and not G.told()
assert S.first(best.name) == net.name; note = " ".join(G.told()); assert net.name in note and f"because {best.name} is missing. Press Download in 'MAGI-2 Home Choose Quality'" in note      # while the newest is missing: an older one, if it is there
two = put(models / "second/latent_upscale_models" / old.name, old); assert S.first(new.name) == old.name and S.first(best.name) == old.name and S._upscalers() == [*first, old.name, "lbh/" + net.name, "other.safetensors"]; G.told()
four = put(models / "second/latent_upscale_models/mine" / best.name, best); assert S._upscalers()[:3] == ["mine/" + best.name, *first[1:]] and S.first(best.name) == best.name and not G.told()
for one in (new, lbh): assert S.first(one.name) == best.name; note = " ".join(G.told()); assert f"{best.name}, because {one.name} is missing." in note and "Download" not in note      # a saved workflow whose file is missing gets the newest, and nobody has to fetch the old one
assert S.first(old.name) == old.name and S.first(net.name) == net.name and not G.told(); four.unlink(); two.unlink()                       # with its files, it keeps its clip
put(file, net, .5); assert offer("upscaler", net.name, lbh.name) == [(net.name, str(file.parent)), place(lbh)]
kinds.pop("latent_upscale_models"); assert offer("upscaler", net.name) == [place(net)] and S._upscalers() == first                                          # an older ComfyUI

# the first network of the list is the default, also for 'Choose Quality'; while its file is missing, that takes the one inside the pack, with a note. Without 'upscaler' it stays pixels, and a damaged file ends in pixels with a note
G, small = importlib.import_module("magi2_pack.engine.settings"), S.MAGI2HomeSmallSteps()
network = lambda *a: small.set({}, None, 4, .75, *a)[0]["small"][0].network
G.told(); assert S.MAGI2HomeSmallSteps.INPUT_TYPES()["optional"]["upscaler"][1]["default"] == best.name and network(S.OWN) == network(os.path.basename(S.INSIDE)) == S.INSIDE and network() is None is network("pixels") and not G.told()
assert importlib.import_module("magi2_pack.engine.upscale").look(S.INSIDE)[0] == "pictures"
assert next(iter(D.UPSCALER.values())) == best == S.KNOWN[D.NEWEST][1] and S.first(best.name) == S.OWN and best.name in " ".join(G.told())
assert small.set({}, None, 4, .75, "pixels")[0] == small.set({}, None, 4, .75, "pixels", 0.)[0] and small.set({}, None, 4, .75, "pixels", .3)[0]["small"][0].detail == .3 and D.CRISP == net.name
real = S.INSIDE
for S.INSIDE, word in ((str(models / "gone"), "missing"), (str(other), "damaged")): assert network(S.OWN) is None and word in " ".join(G.told())
S.INSIDE = real
drives, added = importlib.import_module("magi2_pack.engine.drives"), []
vars(sys.modules["folder_paths"]).update(get_user_directory=lambda: str(models / "user"), add_model_folder_path=lambda kind, path: added.append((kind, path)))
drives.restore(); assert not added
(models / "magi2").mkdir(exist_ok=True); (models / "drive").mkdir()
(models / "magi2/location.txt").write_text(f"{models / 'drive'}\n\nnot/a/whole/path\n{models / 'unplugged'}\n", encoding="utf-8")
drives.restore(); assert {path for _, path in added} == {str(models / "drive" / kind) for kind in drives.KINDS}, added      # the other drive of darkshark's setup
import shutil; shutil.rmtree(models)
print("'Refiner' and 'Small Steps' offer their own files, and find them in other places")

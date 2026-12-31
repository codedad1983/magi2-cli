"""Encoded pictures, videos and sounds on the disk: the same bits with and without them, and never those of another picture, size or file.
python tests/test_kept_inputs.py COMFYUI [wan2.2_vae.safetensors ear_vae.pyt], without a card. Without the files it takes a small VAE with random weights and leaves the sound's own encoder out"""
import asyncio, gc, importlib, os, sys, tempfile, time
from types import SimpleNamespace as N
ROOT, COMFY, FILES = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1]), [os.path.abspath(f) for f in sys.argv[2:4]]
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch, folder_paths
import comfy.sd, comfy.utils
from comfy.ldm.wan.vae2_2 import WanVAE
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
I, R, F, V, K = (importlib.import_module(O.__package__ + "." + name) for name in ("inputs", "references", "frames", "ear_vae", "kept_inputs"))
start, told = time.time(), lambda text: print(f"{time.time() - start:.0f} s: {text}", flush=True)
home = tempfile.mkdtemp(); folder_paths.get_user_directory = lambda: home
where, size = os.path.join(home, "magi2_home", "inputs"), 32
there = lambda: sorted(os.listdir(where)) if os.path.isdir(where) else []
torch.manual_seed(3)

if FILES:
    path = FILES[0]
else:                                                                # a small one with random weights
    build = WanVAE.__init__
    WanVAE.__init__ = lambda self, **k: build(self, **{**k, "dim": 16, "dec_dim": 16})
    path = os.path.join(home, "wan2.2_vae.safetensors")
    with torch.device("meta"): model = WanVAE(z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temperal_downsample=[False, True, True])
    comfy.utils.save_torch_file({k: torch.randn(v.shape, dtype=torch.float16) * .02 for k, v in model.state_dict().items()}, path)


def load(path):
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(path)); vae.patcher.cached_patcher_init = (None, (path, None, None))
    return vae


vae, work = load(path), []
usual = comfy.sd.VAE.encode
def counted(self, x):
    work.append(tuple(x.shape)); return usual(self, x)
comfy.sd.VAE.encode = counted
stream = F.steps_in                                                  # four pictures at a time: the same bits as ComfyUI's own way, which takes over when it fails
def counting(vae, x, check):
    out = stream(vae, x, check)
    if out is not None: work.append("pieces")
    return out
F.steps_in = counting; os.environ["MAGI2_ENCODE_STEPS"] = "1"
clip = torch.nn.functional.interpolate(torch.rand(1, 3, 3, 6, 6), size=(9, size, size), mode="trilinear")[0].permute(1, 2, 3, 0)

# the same bits as without it, and ComfyUI's own
os.environ["MAGI2_KEEP"] = "0"; plain = I.wan(vae, clip); assert not there() and len(work) == 1; del os.environ["MAGI2_KEEP"]
from comfy.latent_formats import Wan22
assert torch.equal(plain, Wan22().process_in(usual(vae, clip).float())[0]), "ComfyUI's own bits"
first = I.wan(vae, clip); assert len(work) == 2 and len(there()) == 1
again = I.wan(vae, clip.clone()); assert len(work) == 2 and torch.equal(first, plain) and torch.equal(again, plain) and again.dtype == plain.dtype, "from the disk"
del vae; gc.collect(); vae = load(path); assert torch.equal(I.wan(vae, clip), plain) and len(work) == 2, "after a restart"             # one at a time: the real one takes 3 GB of RAM

assert work == ["pieces"] * 2
F.steps_in = full = lambda *a: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("out of memory")); os.environ["MAGI2_KEEP"] = "0"
assert torch.equal(I.wan(vae, clip), plain) and work.pop() == (9, size, size, 3); F.steps_in = counting; os.environ["MAGI2_ENCODE_STEPS"] = "0"
assert torch.equal(I.wan(vae, clip), plain) and work.pop() == (9, size, size, 3); os.environ["MAGI2_ENCODE_STEPS"] = "1"; del os.environ["MAGI2_KEEP"]

told("the same bits")
# everything that shapes the result makes another file
others = [clip[:5], clip[:, :-16], clip * .999, clip.flip(0), clip.half()]
for i, x in enumerate(others): I.wan(vae, x); assert len(work) == 3 + i, i
assert len(there()) == 6
count, real = len(work), K._maker; K._maker = lambda *a: ("another PyTorch",); I.wan(vae, clip); assert len(work) == count + 1; K._maker = real
init, vae.patcher.cached_patcher_init = vae.patcher.cached_patcher_init, None; K._seen.clear(); I.wan(vae, clip); assert len(work) == count + 2 and torch.equal(I.wan(vae, clip), plain) and len(work) == count + 2, "a loader that doesn't name its file: by the weights"
vae.patcher.cached_patcher_init = init; K._seen.clear(); count, files = len(work), there(); assert K._vae(vae)
patches, vae.patcher.patches = vae.patcher.patches, {"encoder.conv1.weight": [1]}; assert K._vae(vae) is None; vae.patcher.patches = patches
stamp, K.stamp = K.stamp, lambda p: ("another", 1, 2); assert K._vae(vae) is None; K.stamp = stamp                       # the file was replaced under a loaded VAE
class Fake(comfy.sd.VAE): pass
fake = Fake.__new__(Fake); fake.__dict__.update(vae.__dict__); assert K._vae(fake) is None

told("other files for other pictures")
# too little memory: ComfyUI works in tiles, and that is not kept
def full(*a, **k): raise torch.cuda.OutOfMemoryError("out of memory")
real, vae.first_stage_model.encoder.forward = vae.first_stage_model.encoder.forward, full
vae.encode_tiled_3d = None; del vae.encode_tiled_3d
tiled, comfy.sd.VAE.encode_tiled_3d = comfy.sd.VAE.encode_tiled_3d, lambda self, x, **k: torch.zeros(1, 48, 1, 2, 2)
I.wan(vae, torch.rand(1, size, size, 3)); assert there() == files and "encode_tiled_3d" not in vars(vae); comfy.sd.VAE.encode_tiled_3d = tiled; del vae.first_stage_model.encoder.forward

told("tiles are not kept")
# the switch of the prompts holds for these too
sys.modules["server"] = N(PromptServer=N(instance=N(prompt_queue=N(currently_running={}))))
running = sys.modules["server"].PromptServer.instance.prompt_queue.currently_running
for keep, want in ((True, True), (False, False), (["9", 0], False)):
    running[0] = (0, "id", {"1": {"class_type": "MAGI2HomeTextEncode", "inputs": {"keep": keep}}, "9": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}}}, {}, [])
    assert K.wanted() is want, keep
count, files = len(work), there(); assert torch.equal(I.wan(vae, clip), plain) and len(work) == count + 1 and there() == files; del sys.modules["server"]

told("one switch")
# broken files, a full disk, and the oldest go
some = os.path.join(where, max(there(), key=lambda f: os.path.getmtime(os.path.join(where, f))))
for f in there():
    with open(os.path.join(where, f), "r+b") as file: file.truncate(900)
count = len(work); assert torch.equal(I.wan(vae, clip), plain) and len(work) == count + 1 and torch.equal(I.wan(vae, clip), plain) and len(work) == count + 1
write, K.kept_texts.write = K.kept_texts.write, full; I.wan(vae, clip[:1]); K.kept_texts.write = write
for f in there(): os.remove(os.path.join(where, f))
open(os.path.join(where, "mine.safetensors"), "wb").write(b"m" * 9000)
K.MOST, one = 60000, torch.zeros(48, 1, 8, 8)
for i in range(8):
    K.write(os.path.join(where, f"input_{i}.safetensors"), one + i); os.utime(os.path.join(where, f"input_{i}.safetensors"), (time.time() - 100 + i,) * 2)
assert "input_7.safetensors" in there() and "input_0.safetensors" not in there() and "mine.safetensors" in there() and sum(os.path.getsize(os.path.join(where, f)) for f in there() if f[0] == "i") <= 60000; K.MOST = 1e9
# unused for 7 days: it goes, also when nothing is kept any more
for name in ("input_old", "input_new"):
    K.write(os.path.join(where, f"{name}.safetensors"), one)
for name, days in (("input_old", 8), ("input_new", 6), ("mine", 50)):
    os.utime(os.path.join(where, f"{name}.safetensors"), (time.time() - days * 86400,) * 2)
os.environ["MAGI2_KEEP"] = "0"; K._kept(None, "Picture", lambda whole: one, None, where); del os.environ["MAGI2_KEEP"]
assert "input_old.safetensors" not in there() and "input_new.safetensors" in there() and "mine.safetensors" in there()
for f in there(): os.remove(os.path.join(where, f))

told("broken files, a full disk, the limit")
# sounds, and a whole set of references: the second time nothing is encoded and the card isn't emptied
heard, emptied, N_ = [], [], sys.modules[O.__package__.rsplit(".", 1)[0] + ".nodes"]
real = V.encode if len(FILES) > 1 else lambda file, stats, wave, device, interrupt=None: wave[:, :wave.shape[1] // 1024 * 1024].reshape(2, -1, 32, 32).mean(-1).movedim(0, 1).flatten(1) * 4
def listen(*a, **k): heard.append(1); return real(*a, **k)
V.encode, file = listen, FILES[1] if len(FILES) > 1 else path
empty = I._empty_card
def emptying(*a, **k): emptied.append(1); return empty(*a, **k)
I._empty_card, I._part = emptying, lambda *a: file
tone = {"waveform": torch.sin(torch.arange(3 * 44100) * .05)[None, None] * .1, "sample_rate": 44100}
bundle = R.add(R.add(R.add(None, torch.rand(1, 100, 140, 3)), None, clip.repeat(4, 1, 1, 1), tone, 12.5), None, None, tone)
node, count = I.MAGI2HomeEncodeReferences(), len(work)
def refs(**more): return node.encode(bundle, vae, image_scale=.0625, **more)[0]
os.environ["MAGI2_KEEP"] = "0"; a = refs(); del os.environ["MAGI2_KEEP"]; assert len(work) == count + 2 and len(heard) == 2 and len(emptied) == 1
b = refs(); assert len(work) == count + 4 and len(heard) == 3 and len(emptied) == 2, (len(work) - count, heard, emptied)          # the same sound twice is encoded once
c = refs(); assert len(work) == count + 4 and len(heard) == 3 and len(emptied) == 2
for key in ("ref_images", "ref_videos", "ref_audios"):
    assert len(a[key]) and all(torch.equal(x, y) and torch.equal(x, z) and x.dtype == z.dtype for x, y, z in zip(a[key], b[key], c[key])), key
refs(loudest=-40.); assert len(heard) == 4 and len(work) == count + 4, "only what changed"
own = I.guide(tone, 3., lambda *a: None); n = len(heard); assert torch.equal(own.latent, I.guide(tone, 3., lambda *a: None).latent) and len(heard) == n
assert there() and all(f.startswith("input_") and len(f) == 58 for f in there()), there()
print("kept inputs: the same bits with and without them, other files for other pictures, tiles are not kept, one switch, the oldest go")

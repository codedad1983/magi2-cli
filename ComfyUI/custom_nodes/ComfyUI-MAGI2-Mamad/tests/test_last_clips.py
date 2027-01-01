"""The clips of the last Runs stay in RAM: the same settings give the same clip at once, any other setting makes a new one, and a clip that the user ended doesn't stay.
python tests/test_last_clips.py COMFYUI, without a card and without weights"""
import asyncio, importlib, os, sys, tempfile, types
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
F, S, B, R = (importlib.import_module(O.__package__ + "." + name) for name in ("last_clips", "settings", "give_back", "references"))
made = []


class Session:
    numbers, reports = None, ()

    def run(self, text, noise=None, drive=None, levels=None, **k):
        made.append(1)
        return [(v.float(), s.float()) for v, s in noise] if drive is None else drive(lambda which, video, sound, a, b: (video * .1, sound * .1))


class Home:
    def _begin(self, *a, **k): return Session(), {}
    def _end(self, session): return "report"


text = lambda seed=0: [[torch.rand(1, 6, 5120, generator=torch.Generator().manual_seed(seed)), {O.MARK: True, "pooled_output": None}]]
latent = lambda seconds=1.: O.MAGI2HomeEmptyLatent().make(192, 128, seconds, 12.5)[0]


def sample(model=None, seed=1, steps=3, sampler="euler", positive=None, clip=None, **more):
    node = O.MAGI2HomeKSampler()
    node.home = Home()
    count = len(made)
    out = node._run(model or {}, seed, steps, 1., sampler, "simple", positive or text(), None, clip or latent(), **more)
    S.told()
    return out, len(made) - count


same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a["samples"].unbind(), b["samples"].unbind()))
sample(); assert sample()[1] == 1 and not F._clips                    # not in ComfyUI: every clip is computed

fake = types.ModuleType("server"); before = sys.modules.get("server"); sys.modules["server"] = fake
queue = types.SimpleNamespace(currently_running={})
fake.PromptServer = type("PromptServer", (), {"instance": types.SimpleNamespace(prompt_queue=queue)})
(a, raw, report), n = sample(node_id="7"); assert n == 1 and report == "report"
(b, again, said), n = sample(node_id="9"); assert n == 0 and same(a, b) and said.startswith(F.SAME) and said.endswith("report") and len(again) == len(raw)
b["samples"] = None; assert same(a, sample()[0][0])                   # what the next node does with it doesn't reach the clip here

file = os.path.join(tempfile.mkdtemp(), "lora.safetensors"); open(file, "w").write("one")
for more in (dict(seed=2), dict(steps=4), dict(sampler="uni_pc"), dict(positive=text(1)), dict(clip=latent(2.)), dict(model={"experts": file}), dict(model={"experts": file, "ram_gb": 5}), dict(quality="fast"), dict(bits="2*3"), dict(denoise=.5)):
    assert sample(**more)[1] == 1, more
    assert sample(**more)[1] == 0, more
model = {"experts": file}
os.utime(file, ns=(1, 1)); assert sample(model)[1] == 1 and sample(model)[1] == 0            # the file was replaced

noise = type("Noise", (), {"__init__": lambda self: setattr(self, "seed", 1), "generate_noise": lambda self, x: x["samples"]})()
other = type("Other", (), {"__init__": lambda self: setattr(self, "seed", 1), "generate_noise": lambda self, x: x["samples"]})()
assert sample(noise=noise)[1] == 1 and sample(noise=other)[1] == 1 and sample(noise=noise)[1] == 0
strange = {"options": {"attention": lambda: 0}}
assert sample(strange)[1] == sample(strange)[1] == 1                  # no checksum: computed every time

X = importlib.import_module(O.__package__ + ".small"); ring = types.SimpleNamespace(); ring.model = ring       # Small Steps holds the VAE, whose parts point at each other
small = lambda scale, file: {"small": [X.Choice(2, scale, ring, enlarge=lambda *a: None, network=file)]}
assert sample(small(.5, file))[1] == 1 and sample(small(.5, file))[1] == 0 and sample(small(.75, file))[1] == 1
os.utime(file, ns=(2, 2)); assert sample(small(.5, file))[1] == 1     # another upscaler under the same name
clip = latent(); clip["more"] = ring; assert sample(seed=60, clip=clip)[1] == 1

make = O.MAGI2HomeKSampler._make


def stopped(self, *a, **k):
    out = make(self, *a, **k); self.whole = False
    return out


O.MAGI2HomeKSampler._make = stopped; assert sample(seed=50)[1] == sample(seed=50)[1] == 1; O.MAGI2HomeKSampler._make = make          # 'Take it now'

sample(); os.environ["MAGI2_KEEP"] = "0"; assert sample()[1] == 1; del os.environ["MAGI2_KEEP"]; assert sample()[1] == 0
queue.currently_running[0] = (0, "id", {"1": {"class_type": "MAGI2HomeTextEncode", "inputs": {"keep": False}}}); assert sample()[1] == 1; queue.currently_running.clear()

for seed in range(100, 130):
    sample(seed=seed)
assert len(F._clips) == F.CLIPS and sample(seed=129)[1] == 0 and sample(seed=100)[1] == 1
F.MOST = 1; sample(seed=200); assert len(F._clips) == 1 and sample(seed=200)[1] == 0

Queue = type("Queue", (), {"currently_running": (), "get_flags": lambda self: self.flags})
B.watch(Queue); q = Queue(); q.flags = {"unload_models": True}; q.get_flags(); assert F._clips
q.flags = {"free_memory": True}; q.get_flags(); assert not F._clips
sys.modules.pop("server"); before and sys.modules.update(server=before)
print("The clips of the last Runs: all good")

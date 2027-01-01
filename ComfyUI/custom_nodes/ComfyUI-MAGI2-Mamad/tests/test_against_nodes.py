"""The negative prompt from 'MAGI-2 Home Text Encode' to the session, with the real ComfyUI and a session that only looks. python tests/test_against_nodes.py COMFYUI, without a card and without weights"""
import asyncio, importlib, os, sys
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
N, A, J = (importlib.import_module(O.__package__.removesuffix(".engine") + "." + name) for name in ("nodes", "engine.against", "engine.texts"))
made = {}


def encode(encoder, prompts, *a):
    return [made.setdefault(p, torch.randn(5 + len(p), 5120, generator=torch.Generator().manual_seed(len(p)))) for p in prompts]


N.encode_prompts = encode
write = lambda *a, **k: N.MAGI2HomeTextEncode().encode("file", *a, **k)[0]
off, on, second = write("a street"), write("a street", negative="text, logo", negative_strength=3.), write("a harbour", negative="boats")
assert A.KEY not in off[0][1] and A.KEY not in write("a street", negative="  ")[0][1] and A.KEY not in write("a street", negative="text", negative_strength=0.)[0][1]
assert torch.equal(on[0][0], off[0][0]) and on[0][1][A.KEY][0].strength == 3. and on["text"].shape == (13, 5120)


class Session:
    numbers, reports = None, ()

    def run(self, text, noise=None, drive=None, **k):
        seen.append((len(text), drive is not None))
        if drive is None:
            return [(v.float(), s.float()) for v, s in noise]
        return drive(lambda which, video, sound, a, b: (video * .1, sound * .1))


class Home:
    screen = None

    def _begin(self, model=None, **k):
        seen.append(model.get("options"))
        return Session(), {}

    def _end(self, session):
        return "made up"


O.MAGI2HomeSampler, O._empty_card = Home, lambda *a, **k: None
latent = O.MAGI2HomeEmptyLatent().make(64, 64, .5, 12.5)[0]
files, seen = dict(options=dict(attention=None), loras=()), []


def sample(positive, cfg=1., sampler="euler", negative=None, latent=latent):
    seen.clear()
    O.MAGI2HomeKSampler()._run(files, 1, 3, cfg, sampler, "simple", positive, negative, latent)
    options, run = seen[0], seen[1]
    return [] if not options.get("against") else [(c.strength, c.text) for c in options["against"]], run


same = lambda found, *want: len(found) == len(want) and all(a == b and torch.equal(x, y) for (a, x), (b, y) in zip(found, want))
one, two = (3., made["text, logo"]), (2.5, made["boats"])
assert sample(off) == ([], (1, False)) and files == dict(options=dict(attention=None), loras=())
found, run = sample(on)
assert same(found, one) and run == (1, False), "our own loop still makes it"
found, run = sample(on, sampler="heun")
assert same(found, one) and run == (1, True)
found, run = sample(on, cfg=2., negative=write("ugly"))
assert same(found, one) and run == (2, True)
every = J.MAGI2HomeJoinTexts.execute(dict(text_1=on, text_2=second, text_3=off)).args[0]
found, run = sample(every)
assert same(found, one, two) and run == (3, False)
print("against, nodes: ok")
os._exit(0)

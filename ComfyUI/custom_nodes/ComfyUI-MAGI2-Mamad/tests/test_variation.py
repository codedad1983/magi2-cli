"""'MAGI-2 Home Variation': with 0 the noise of the clip itself, bit for bit, and in between noise of strength 1. python tests/test_variation.py COMFYUI, without a card"""
import asyncio, importlib, logging, os, sys
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeKSamplerAdvanced"].__module__]
C, V, G = (importlib.import_module(O.__package__ + "." + name) for name in ("continued", "variation", "generations"))
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)
seen, seeds = [], []


class Session:
    numbers = None

    def run(self, text, noise=None, **k):
        seen.append(noise)
        seeds[:] = k["seed"]
        return [(v.clone(), s.clone()) for v, s in noise]


class Home:
    screen = None

    def _begin(self, *a, **k):
        return Session(), {}

    def _end(self, session):
        return "report"


def start(latent, seed=42, noise=None):
    """The noise with which the sampler begins"""
    node = O.MAGI2HomeKSamplerAdvanced(); node.home = Home(); seen.clear()
    node.sample({}, "enable", seed, 3, 1., "euler", "simple", [[torch.rand(1, 6, 5120), {O.MARK: True, "pooled_output": None}]], latent, 0, 10000, "disable", "balanced", "auto", O.SHIFT, O.SOUND_SHIFT, noise=noise)
    return seen[0]


def make(*values, **more):
    return nodes.NODE_CLASS_MAPPINGS["MAGI2HomeVariation"]().make(*values, **more)[0]


empty = lambda clips: nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"]().make(192, 128, 2., 12.5, batch_size=clips)[0]
same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b))
like = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()

for latent in (empty(1), {**empty(1), C.AFTER: "a scene"}):          # a continued clip has a noise of its own
    own, = start(latent)
    assert same(start(latent, 7, make(42, 0., 5))[0], own), "0 is the clip itself, whatever the sampler's seed"
    far, = start(latent, 7, make(42, 1., 5))
    assert abs(like(far[0], own[0])) < .05 and abs(far[0].std() - 1) < .03, "1 is another clip"
    for share in (.2, .5):                                           # the same number twice
        for a, b in zip(start(latent, 7, make(42, share, 42))[0], own):
            assert abs(a.std().item() - b.std().item()) < .03 and like(a, b) < .99, (share, a.std())
    for share in (.1, .2, .5):
        one, = start(latent, 7, make(42, share, 5))
        for a, b in zip(one, own):
            assert abs(a.std().item() - b.std().item()) < .03 and abs(like(a, b) - V.math.cos(share * V.math.pi / 2)) < .05, (share, a.std(), like(a, b))
one, = start(empty(1), 7, make(42, .3, 5, sound_variation=0.))
own, = start(empty(1))
assert torch.equal(one[1], own[1]) and not torch.equal(one[0], own[0]), "the sound of the clip, another picture"

four = start(empty(4), 7, make(42, .2, 5))
assert len(four) == 4 and all(same(four[b], start(empty(1), 7, make(42, .2, 5 + b))[0]) for b in range(4)), "each of four can be made alone"
start(empty(4), 7, make(42, .2, 5)); assert seeds == [42] * 4, "all four belong to the clip with this seed"
start(empty(4)); assert seeds == [42, 43, 44, 45], "without a variation as before"
latent = {"samples": empty(4)["samples"]}
whole = make(42, .2, 5).generate_noise(latent)
for b in range(4):                                                   # generations side by side
    part = G.OneNoise(make(42, .2, 5), 4, b).generate_noise(G.clips_of(latent, [b]))
    assert G.OneNoise(make(42, .2, 5), 4, b).seed == 42
    assert all(torch.equal(x[0], y[b]) for x, y in zip(part.unbind(), whole.unbind()))
print("all right")

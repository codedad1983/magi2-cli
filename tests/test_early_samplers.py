"""'Take it now' when one of ComfyUI's samplers leads: cfg, heun, Small Steps, several clips, a given picture. python tests/test_early_samplers.py COMFYUI, without a card"""
import asyncio, importlib, logging, os, sys
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeKSamplerAdvanced"].__module__]
E, X = (importlib.import_module(O.__package__ + "." + name) for name in ("early", "small"))
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)
clean, press, passes = [], [None], [0]


class Session:
    numbers = None

    def run(self, texts, noise=None, drive=None, small=None, **k):
        def call(which, video, sound, tv, ta):
            passes[0] += 1
            if passes[0] == press[0]:
                assert E.take(E.active().run_id)[0] == 200 and E.take(E.active().run_id)[0] == 200       # twice does no harm
            v, a = (video * .7 + which).sin(), (sound * .4 - which).cos()
            level = lambda t, x: t.view(-1, *video.shape[2:]) if torch.is_tensor(t) and x is video else t.view(-1, 1) if torch.is_tensor(t) and t.ndim else t
            clean[:] = [(video - level(tv, video) * v, sound - level(ta, sound) * a)]
            return v, a
        call.change = lambda work: work()
        assert drive, "ComfyUI's sampler should lead here"
        return drive(call)


class Home:
    screen = None

    def _begin(self, *a, **k):
        return Session(), {}

    def _end(self, session):
        return "report"


def run(at=None, sampler="dpmpp_2m", cfg=1., clips=1, small=(), steps=6, first=False):
    passes[0], press[0] = 0, at
    latent = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"]().make(192, 128, 2., 12.5, batch_size=clips)[0]
    if first:
        video, sound = latent["samples"].unbind()
        given, mask = torch.full_like(video, .3), [torch.ones(1, 1, *video.shape[2:]), torch.ones(1, 1, sound.shape[2])]
        mask[0][:, :, :1] = 0
        latent = {**latent, "samples": type(latent["samples"])((given, sound)), "noise_mask": type(latent["samples"])(mask)}
    node, text = O.MAGI2HomeKSamplerAdvanced(), lambda n: [[torch.full((1, 6, 5120), n), {O.MARK: True, "pooled_output": None}]]
    node.home = Home(); torch.manual_seed(1)
    more = dict(negative=text(.5)) if cfg != 1 else {}
    out = node.sample(dict(small=list(small)) if small else {}, "enable", 42, steps, cfg, sampler, "simple", text(.2), latent, 0, 10000, "disable", "balanced", "auto", O.SHIFT, O.SOUND_SHIFT, **more)
    assert E.active() is None and not E._runs
    return [x.clone() for x in out[0]["samples"].unbind()], out[1]


near = lambda a, b: torch.allclose(a.float(), b.float(), atol=2e-3)
same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b))
whole, _ = run()
for k in range(1, 6):
    taken, raw = run(k)
    assert passes[0] == k and near(raw[0][0], clean[0][0]) and near(raw[0][1], clean[0][1]) and not near(taken[0], whole[0]), k
assert same(run(6)[0], whole) and same(run()[0], whole)
print("another sampler: its idea of the clip at that step; pressed in the last step or never, the clip is the same")
for name, cfg, each in (("euler", 3., 2), ("heun", 1., 2), ("heun", 2., 4), ("res_multistep", 1., 1), ("uni_pc", 1., 1)):
    full, _ = run(sampler=name, cfg=cfg); n = passes[0]
    out, _ = run(each + 1, name, cfg)
    assert passes[0] < n and out[0].shape == full[0].shape and torch.isfinite(out[0]).all() and not same(out, full), (name, cfg, passes, n)
    assert same(run(sampler=name, cfg=cfg)[0], full)
print("cfg, heun, res_multistep and uni_pc")
choice = [X.Choice(3, .5, None, enlarge=lambda x, h, w: torch.nn.functional.interpolate(x, size=(h, w)))]
full, _ = run(small=choice); assert passes[0] == 6
for k in range(1, 6):
    out, raw = run(k, small=choice); video, sound = clean[0]
    assert passes[0] == k and out[0].shape == full[0].shape and near(raw[0][1], sound), (k, raw[0][1].std(), sound.std())
    assert near(raw[0][0], video if k > 3 else choice[0].enlarge(video, *raw[0][0].shape[-2:])), k
print("Small Steps: at the clip's own size, with the right sound")
three, _ = run(clips=3)
out, raw = run(9, clips=3)
assert len(out[0]) == 2 == len(raw) and torch.equal(out[0][0], three[0][0]) and passes[0] == 9, (out[0].shape, passes)
print("several clips, one after the other: those before are whole, the ones after it are not begun")
out, _ = run(2, first=True)
assert near(out[0][:, :, :1], torch.full_like(out[0][:, :, :1], .3)), out[0][:, :, 0].std()
print("a given picture stays")
print("all fine")

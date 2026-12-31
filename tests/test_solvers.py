"""uni_pc, res_multistep and dpmpp_2m in our own loop give the clip that ComfyUI's samplers give. python tests/test_solvers.py COMFYUI, without a card"""
import asyncio, importlib, logging, os, sys
from types import SimpleNamespace as N
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
import comfy.samplers
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeKSamplerAdvanced"].__module__]
steps, C = (importlib.import_module(O.__package__ + "." + name) for name in ("steps", "cancel"))
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)
idea = lambda video, sound, tv, ta, k=0.: ((video * .7 + tv * 2 + k + sound.mean()).sin(), (sound * .4 - ta - k + video.mean()).cos())        # what the model thinks of the clip
asked, ways = [], []


class Model:
    def step(self, clips, states, tv, ta, plan, loader, tick):
        assert all(len(state) == 2 for state in states)
        asked.append([[x.clone() for x in state] for state in states] + [tv, ta])
        return [tuple((x - d) / t for x, d, t in zip(state, idea(*state, tv, ta, clip.k), (tv, ta))) for clip, state in zip(clips, states)]


def clip(video, sound, k=0.):
    return N(video=video.clone(), audio=sound.clone(), grid=tuple(video.shape[1:]), frames={}, sound=None, k=k)


# ---- against ComfyUI's functions, all numbers of steps, also when the last level is not 0 as in Small Steps

torch.manual_seed(1)
start = torch.randn(48, 5, 4, 6), torch.randn(16, 64)
for name in steps.SOLVERS:
    for n in (*range(1, 9), 16):
        for end in {n, max(1, n // 2)}:
            if name.startswith("uni") and end < 2:
                continue                                             # ComfyUI's UniPC needs two steps
            a, b = (level[:end + 1] for level in steps.schedule(n))
            asked.clear()
            ours, = steps.sample(Model(), None, None, [clip(*start)], (a, b), solver=name)
            mine, theirs = list(asked), []

            def comfys(x, sigma, **k):
                """Video and sound in one row on the video's levels, as our MODEL hands them to ComfyUI's samplers."""
                tv = float(sigma.flatten()[0]); ta = O.level_of(tv, 7., 3.)
                video, sound = x[0, :start[0].numel()].view(start[0].shape), x[0, start[0].numel():].view(start[1].shape) * ta / tv
                theirs.append([[video, sound], tv, ta])
                v, s = idea(video, sound, tv, ta)
                return torch.cat((v.flatten(), s.flatten() * 7 / 3))[None]
            comfys.inner_model = N(model_patcher=N(get_model_object=lambda name: N(noise_scale=1.)))
            sampler = comfy.samplers.sampler_object(name)
            out = sampler.sampler_function(comfys, torch.cat([x.flatten() for x in start])[None].clone(), torch.tensor(a), extra_args={}, disable=True)
            assert len(mine) == len(theirs) == end, (name, n, end, len(mine), len(theirs))
            for i, (x, y) in enumerate(zip(mine, theirs)):
                assert all(torch.allclose(p, q, atol=2e-4) for p, q in zip(x[0], y[0])), (name, n, end, i, [(p - q).abs().max() for p, q in zip(x[0], y[0])])
            last = a[-1] or (1e-3 if name.startswith("uni") else 0)      # UniPC there stops at 0.001
            video = out[0, :start[0].numel()].view(start[0].shape) / (1 - (last if not a[-1] else 0))
            assert torch.allclose(ours[0], video, atol=1e-2 if last == 1e-3 else 2e-4), (name, n, end, (ours[0] - video).abs().max())
print("1 to 8 and 16 steps: every step starts from the same clip as in ComfyUI's samplers")

# ---- at noise level 0.5, against 4,000 steps of euler


def halfway(name, n):
    asked.clear()
    steps.sample(Model(), None, None, [clip(*start)], steps.schedule(n), solver=name)
    return torch.cat([x.flatten() for x in asked[n - n // 8][0]]).double()


exact = halfway("euler", 4000)
off = {name: [float((halfway(name, n) - exact).square().mean().sqrt()) for n in (8, 40, 80)] for name in steps.SOLVERS}
print("8, 40 and 80 steps, distance: " + "; ".join(f"{name} {x:.4f} {y:.5f} {z:.6f}" for name, (x, y, z) in off.items()))
assert all(x[1] < .3 * off["euler"][1] and x[2] < x[1] / 3 for name, x in off.items() if name != "euler"), off

# ---- going on after every step, and a clip that leaves its group

two = lambda: [clip(*start), clip(start[0].flip(1), start[1].flip(0), .3)]
for name in steps.SOLVERS:
    kept, levels = [], steps.schedule(8)
    whole = steps.sample(Model(), None, None, two(), levels, keep=lambda i, states: kept.append((i, [[x.clone() for x in state] for state in states])), solver=name)
    alone = [steps.sample(Model(), None, None, [one], levels, solver=name)[0] for one in two()]
    assert all(len(state) == 2 for state in whole) and all(torch.equal(x, y) for p, q in zip(whole, alone) for x, y in zip(p, q)), name
    assert [i for i, _ in kept] == list(range(1, 8))
    for at in kept:
        again = steps.sample(Model(), None, None, two(), levels, begin=at, solver=name)
        assert all(torch.equal(x, y) for p, q in zip(whole, again) for x, y in zip(p, q)), (name, at[0])
    with C.ClipCancel(3) as ctl:                                     # the second of three is stopped after step 3
        left = steps.sample(Model(), None, None, [*two(), clip(*start, .6)], levels, after=lambda i, ideas: i == 2 and ctl.request(1), cancel=ctl, solver=name)
    third, = steps.sample(Model(), None, None, [clip(*start, .6)], levels, solver=name)
    assert len(left) == 2 and all(torch.equal(x, y) for p, q in zip(left, (alone[0], third)) for x, y in zip(p, q)), name
print("two clips side by side as alone, one of three stopped, and going on after every step: the same bit for bit")


# ---- through our own Sampler (Advanced), against the way with ComfyUI's loop in the lead

class Session:
    numbers = None

    def __init__(self, levels):
        self.levels = levels

    def run(self, texts, noise=None, drive=None, small=None, solver="euler", seed=0, **k):
        ways.append("theirs" if drive else solver)
        if drive:
            def call(which, video, sound, tv, ta):
                asked.append([[video.clone(), sound.clone()], tv, ta])
                return tuple((x - d) / t for x, d, t in zip((video, sound), idea(video, sound, tv, ta), (tv, ta)))
            call.change = lambda work: work()
            return drive(call)
        return steps.sample(Model(), None, None, [clip(*one) for one in noise], self.levels, solver=solver)


class Home:
    screen = None

    def _begin(self, *a, levels=None, **k):
        return Session(levels), {}

    def _end(self, session):
        return "report"


def run(name, count=8, clips=1, cfg=1., ours=True, scheduler="simple"):
    asked.clear(), ways.clear()
    latent = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"]().make(96, 64, 1., 12.5, batch_size=clips)[0]
    node, text = O.MAGI2HomeKSamplerAdvanced(), lambda n: [[torch.full((1, 6, 5120), n), {O.MARK: True, "pooled_output": None}]]
    node.home, own = Home(), O._own_way
    O._own_way = own if ours else lambda *a: False
    try:
        more = dict(negative=text(.5)) if cfg != 1 else {}
        out = node.sample({}, "enable", 42, count, cfg, name, scheduler, text(.2), latent, 0, 10000, "disable", "balanced", "auto", O.SHIFT, O.SOUND_SHIFT, **more)
    finally:
        O._own_way = own
    return [x.clone().float() for x in out[0]["samples"].unbind()], list(asked), list(ways)


for name in steps.SOLVERS:
    for count, scheduler in ((8, "simple"), (3, "simple"), (6, "beta")):
        a, mine, way = run(name, count, scheduler=scheduler)
        b, theirs, other = run(name, count, ours=False, scheduler=scheduler)
        assert way == [name] and other == ["theirs"] and len(mine) == len(theirs) == count, (name, way, other, len(mine), len(theirs))
        for x, y in zip(mine, theirs):
            assert all(torch.allclose(p, q, atol=5e-4) for p, q in zip(x[0], y[0])) and abs(x[1] - y[1]) < 1e-5 and abs(x[2] - y[2]) < 1e-5, (name, count, scheduler)
        assert all(torch.allclose(p, q, atol=2e-2) for p, q in zip(a, b)), (name, count, [(p - q).abs().max() for p, q in zip(a, b)])
        if scheduler == "simple":
            assert max(abs(x[1] - y) for x, y in zip(mine, steps.schedule(count)[0])) < 1e-6, "MAGI-2's own noise levels"
print("through the node: the same clip as with ComfyUI's loop, at MAGI-2's own noise levels")
for name in steps.SOLVERS:
    three, _, way = run(name, clips=3)
    first, _, _ = run(name)
    assert way == [name] and three[0].shape[0] == 3 and torch.equal(three[0][:1], first[0]) and torch.equal(three[1][:1], first[1])
print("three clips side by side")
for name, cfg in (("uni_pc", 3.), ("heun", 1.), ("dpmpp_3m_sde", 1.)):
    assert run(name, cfg=cfg)[2] == ["theirs"], name
print("cfg above 1 and the other samplers stay with ComfyUI's loop")
print("all fine")

# ---- beside a given clip at level 0.98, some cells begin from pure noise: after the first step all are where they belong

want, voice, noise = torch.randn(48, 5, 4, 6), torch.randn(16, 64), torch.randn(48, 5, 4, 6)
new = torch.zeros(5, 4, 6, dtype=torch.bool); new[2:, :, 4:] = True
told = []


class Knows:
    def step(self, clips, states, tv, ta, plan, loader, tick, **timing):
        told.append((states[0][0].clone(), tv, timing))
        return [((states[0][0] - want) / tv.view(5, 4, 6).clamp_min(1e-9), (states[0][1] - voice) / ta)]


a, b = [.98, .9, .6, 0.], [1., .8, .4, 0.]
for name in steps.SOLVERS:
    told.clear()
    one = clip(torch.where(new, noise, .98 * noise + .02 * want), voice * 0 + 1)
    one.new, one.frames = new, {0: want[:, :1]}
    video, sound = steps.sample(Knows(), None, None, [one], (a, b), solver=name)[0]
    (_, first, about), (then, second, usual) = told[:2]
    assert torch.equal(first.view(5, 4, 6)[0], torch.zeros(4, 6)) and torch.allclose(first.view(5, 4, 6)[1:], torch.where(new, 1., .98)[1:]) and about == {"schedule_level": .98}, name
    assert torch.allclose(second.view(5, 4, 6)[1:], torch.full((4, 4, 6), .9)) and not usual and torch.allclose(then[:, 1:], (.9 * noise + .1 * want)[:, 1:], atol=1e-5), name
    assert torch.allclose(video, want, atol=1e-5) and torch.allclose(sound, voice, atol=1e-5), name
print("cells that a given clip leaves open begin from pure noise, and go on with the others")

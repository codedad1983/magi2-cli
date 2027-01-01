"""The sampler reads its first step while the prompt is encoded: with your own noise levels (sigmas) too, and for exactly the clip that follows. python tests/test_ahead.py COMFYUI, without a card"""
import asyncio, logging, os, sys
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
from comfy.model_management import InterruptProcessingException
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeKSamplerAdvanced"].__module__]
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)
asked, prepared = [], []


class Enough(InterruptProcessingException):
    pass


class Session:
    numbers = None

    def prepare(self, **k):
        prepared.append(asked[-1])

    def run(self, *a, **k):
        raise Enough


class Home:
    screen = None

    def _begin(self, model, seconds, fps, steps, bits, video_shift, audio_shift, node_id, **more):
        asked.append(dict(more, refs=None, seconds=seconds, fps=fps, steps=steps, bits=bits, shifts=(video_shift, audio_shift)))
        return Session(), {}

    def _end(self, session):
        return "report"


def both(sigmas=None, loras=(), steps=8, start=0, end=10000, scheduler="simple", cfg=1., shift=O.SHIFT):
    """-> what was prepared while the text is encoded, or None, and what the clip itself then asks for"""
    asked.clear(); prepared.clear()
    node = O.MAGI2HomeKSamplerAdvanced(); node.home = Home()
    latent = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"]().make(192, 128, 2., 12.5)[0]
    same = dict(model={"loras": list(loras)}, steps=steps, cfg=cfg, sampler_name="euler", scheduler=scheduler, latent_image=latent, start_at_step=start, end_at_step=end, quality="balanced", bits="auto",
                video_shift=shift, audio_shift=O.SOUND_SHIFT, sigmas=sigmas)
    assert node.check_lazy_status(**same) == ["positive"]
    first = prepared[0] if prepared else None
    text = [[torch.full((1, 6, 5120), .2), {O.MARK: True, "pooled_output": None}]]
    try:
        node.sample(add_noise="enable", noise_seed=42, positive=text, return_with_leftover_noise="disable", **same)
    except Enough:
        pass
    assert node.check_lazy_status(positive=text, **same) == [] and len(prepared) <= 1
    return first, asked[-1]


late = {"path": "late.safetensors", "strength": 1., "first": 5, "last": 10000}
four = [1., .9375, .8333, .625, 0.]
for loras in ((), (late,)):
    for sigmas in (None, torch.tensor(four), torch.tensor(four, dtype=torch.float64), torch.tensor(O.schedule(8)[0], dtype=torch.float32), torch.tensor(O.schedule(8, short=4)[0], dtype=torch.float32)):
        for scheduler in ("simple", "beta") if sigmas is not None else ("simple",):
            first, clip = both(sigmas, loras, scheduler=scheduler)
            assert first and first == clip, (sigmas, loras, first, clip)
            assert len(first["levels"][0]) == (9 if sigmas is None else len(sigmas)) and first["steps"] == len(first["levels"][0]) - 1
first, clip = both(torch.tensor(four), shift=5.)
assert first == clip and max(abs(a - b) for a, b in zip(first["levels"][0], four)) < 1e-6
print("with your own noise levels, the first step is read ahead, for the same clip")
for more in (dict(start=1), dict(end=3), dict(cfg=3.)):
    assert both(torch.tensor(four), **more)[0] is None, more
assert both(None, end=5)[0] is None and both(None, scheduler="beta")[0] is None
assert both(torch.tensor([.9, .5, .2]))[0] is None                   # they don't end at 0
print("where ComfyUI's sampler leads, nothing is read ahead")

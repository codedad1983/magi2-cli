"""'MAGI-2 Home Match Look' in ComfyUI. python tests/test_look_node.py COMFYUI, without a card"""
import asyncio, importlib, os, sys
from fractions import Fraction
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
from comfy_api.latest import InputImpl, Types
C = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeMatchLook"]
N = sys.modules[C.__module__]; L = N.L
C.hidden = type("Hidden", (), {"unique_id": None})
ramp = torch.stack([.3 + .5 * torch.linspace(0, 1, 96).expand(64, -1), .35 + .4 * torch.linspace(0, 1, 64)[:, None].expand(-1, 96), .5 - .3 * torch.linspace(0, 1, 96).expand(64, -1)], -1)
clip, like = ramp.expand(6, -1, -1, -1).clone(), (ramp * torch.tensor([.72, .56, .4]) + .1 + .02 * torch.randn(3, 64, 96, 1)).clamp(0, 1)
sound = {"waveform": torch.rand(1, 2, 9600), "sample_rate": 16000}
video = InputImpl.VideoFromComponents(Types.VideoComponents(images=clip, audio=sound, frame_rate=Fraction(10)))
usual = dict(colors=1., grain=1., contrast=1., grain_seed=0, fps=12.5)

t = torch.from_numpy(L.table(N.seen(clip), N.seen(like))).float()
assert (N.through(clip[:1], t)[0].double() - torch.from_numpy(L.applied(clip[0].double().numpy(), t.double().numpy()))).abs().max() < 1e-5      # red, green and blue in the right order
before = clip.clone()
film, images = C.execute(video, like, **usual).args
parts = film.get_components()
assert images.shape == clip.shape and torch.equal(parts.images, images) and parts.frame_rate == 10 and torch.equal(parts.audio["waveform"], sound["waveform"]) and torch.equal(clip, before)
assert 0 <= images.min() and images.max() <= 1 and abs(images.mean() - like.mean()) < .01 < abs(clip.mean() - like.mean())
assert abs(N.seen(images)[2] - .02) < .004 and not torch.equal(images[0], images[1])                       # its grain, another one on each frame
assert torch.equal(C.execute(clip, like, **usual).args[1], images)                      # pictures instead of a video, and the same on every run
assert C.execute(clip, like, **usual).args[0].get_components().frame_rate == Fraction(25, 2)
off = C.execute(clip, like, **{**usual, "colors": 0., "grain": 0.}).args[1]; assert torch.equal(off, clip)
smooth = C.execute(clip, like[:1], **{**usual, "grain": 0.}).args[1]; assert torch.equal(smooth[0], smooth[5])  # one change for the whole clip
C.execute(clip[:1, :2, :2], torch.cat([like, like[..., :1]], -1), **usual)                                   # the smallest clip, and a picture with transparency
print("ok")

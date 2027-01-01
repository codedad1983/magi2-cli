"""The join of a continued clip: too much fine detail and a jump in broad areas go away, a new scene stays as it is.   python tests/test_seam.py COMFYUI"""
import importlib, os, sys

import torch

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.abspath(sys.argv[1]), os.path.dirname(here)]
sys.argv[1:] = []
from comfy.cli_args import args
args.cpu = not torch.cuda.is_available()
S = importlib.import_module(os.path.basename(here) + ".engine.seam")
torch.manual_seed(1)
# finished pictures
pic = torch.nn.functional.interpolate(torch.rand(1, 3, 12, 20), size=(192, 320), mode="bicubic")[0].movedim(0, -1).clamp(0, 1) * .5 + .2
grain = torch.randn(192, 320, 1) * .02
clip = (pic + grain).expand(8, -1, -1, -1).clone()
new = (pic + 1.3 * grain + .015).expand(30, -1, -1, -1).clone()
S.blend(clip[-2:], new, 12.5)
assert (new[0].mean() - clip[-1].mean()).abs() < .002 and abs(new[-1].mean() - clip[-1].mean() - .015) < 1e-3
S.even(clip[-4:], new, 12.5)
strong = lambda x: S.bands(x[None])[0].square().mean().sqrt()
assert all(abs(strong(x) / strong(clip[0]) - 1) < .05 for x in new[::7]), [strong(x) / strong(clip[0]) for x in new[::7]]
for work in (S.blend, S.even):
    new = torch.rand(3, 192, 320, 3) * .1 + .9 * (pic < .4)
    was = new.clone()
    work(clip[-4:], new, 12.5)
    assert torch.equal(new, was)
print("the new part begins as the old one ends")

"""Every size that 'Empty Latent' offers, with every scale of 'Small Steps': the small steps are smaller, and each way to enlarge ends at the size of the clip. Without a card.
python tests/test_shapes.py"""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch, torch.nn.functional as F
from engine import small as S, upscale as U

text = open(os.path.join(ROOT, "web", "shapes.js"), encoding="utf-8").read()
sizes = sorted({tuple(json.loads(pair)) for pair in re.findall(r"\[\d+, \d+\]", text)}); assert len(sizes) == 20, sizes
sizes = sorted({*sizes, *((h, w) for w, h in sizes)})                                        # also upright
torch.manual_seed(1)
nets = [U.Resizer(n=32, blocks=1).eval(), U.Resizer(n=32, blocks=1, more=True).eval()]
pictures = U.Pictures(8, 1, 1).eval()
count = 0
with torch.no_grad():
    for W, H in sizes:
        assert W % 16 == H % 16 == 0
        for scale in (.25, .5, .6, .75, .9):
            w, h = S.size_for(W, H, scale); assert w % 16 == h % 16 == 0 and w <= W and h <= H and w * h < W * H, (W, H, scale, w, h)
            clean, a, b = torch.randn(48, 1, h // 16, w // 16), H // 16, W // 16
            assert S.by_latents(torch.device("cpu"))(clean, a, b).shape == (48, 1, a, b), (W, H, scale)
            for net in nets:
                x = net(clean.transpose(0, 1), b / (w // 16), {}); assert x.shape[-1] >= b and a - x.shape[-2] <= 1, (W, H, scale, x.shape)      # a missing row at the bottom is repeated
            if W * H <= 1280 * 720 and scale in (.5, .75):
                for net in (None, pictures):
                    x = S._grower(clean, a, b, net)(torch.rand(1, 3, h, w)); assert x.shape == (1, 3, H, W), (W, H, scale, x.shape)
            count += 1
print(f"{len(sizes)} sizes, {count} combinations: all right")

"""Two small networks that enlarge the latents of the Wan 2.2 VAE, without the way through the pictures. Each is known by the names in its file:
LBH's Wan 2.2 resizer (any ratio, every latent frame alone) and DreamX-Creator's Flash upsampler (only twice the size, looks at the latent frame before).
Rebuilt from the authors' code: github.com/LBH-123-AI/Comfyui-Wan-latent-Resizer and github.com/AMAP-ML/DreamX-Creator, both Apache 2.0."""
import torch
import torch.nn.functional as F
from torch import nn

TOGETHER = 4                                                          # latent frames at once
LBH, FROM = "wan2.2_latent_resizer_fp16.safetensors", "102 MB, huggingface.co/LBH-123-AI/Wan-latent-Resizer"


def norm(n):
    return nn.GroupNorm(32, n)


class Look(nn.Module):
    """Every place of a frame looks at all others."""
    def __init__(self, n):
        super().__init__()
        self.norm = norm(n)
        self.q, self.k, self.v, self.proj_out = (nn.Conv2d(n, n, 1) for _ in range(4))

    def forward(self, x, _):
        h = self.norm(x)
        q, k, v = (f(h).flatten(2).transpose(1, 2)[:, None] for f in (self.q, self.k, self.v))
        return x + self.proj_out(F.scaled_dot_product_attention(q, k, v)[:, 0].transpose(1, 2).reshape(x.shape))


class Block(nn.Module):
    def __init__(self, n, told):
        super().__init__()
        self.in_layers = nn.Sequential(norm(n), nn.SiLU(), nn.Conv2d(n, n, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(told, 2 * n))
        self.out_norm = norm(n)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(), nn.Conv2d(n, n, 3, padding=1))

    def forward(self, x, told):
        scale, shift = self.emb_layers(told)[..., None, None].chunk(2, 1)
        return x + self.out_layers(self.out_norm(self.in_layers(x)) * (1 + scale) + shift)


class Resizer(nn.Module):
    """LBH's network: 10 blocks at the small size, a plain filter, 10 blocks at the large one. It is told the ratio."""
    def __init__(self, channels=48, n=256, blocks=10, told=64):
        super().__init__()
        half = lambda: nn.ModuleList(x for i in range(blocks) for x in (*([Look(n)] if i in (1, blocks - 1) else ()), Block(n, told)))
        self.conv_in = nn.Conv2d(channels, n, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, told), nn.SiLU(), nn.Linear(told, told))
        self.in_blocks, self.out_blocks = half(), half()
        self.norm_out, self.conv_out = norm(n), nn.Conv2d(n, channels, 3, padding=1)

    def forward(self, x, ratio, keep):
        told = self.embed(x.new_tensor([[ratio - 1]]))
        x = self.conv_in(x)
        for one in self.in_blocks:
            x = one(x, told)
        x = F.interpolate(x, scale_factor=ratio * (1 + 1e-12), mode="bilinear")
        for one in self.out_blocks:
            x = one(x, told)
        return self.conv_out(F.silu(self.norm_out(x)))


class Before(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2 * n, n, 3, padding=1), nn.ReLU(), nn.Conv2d(n, n, 3, padding=1), nn.ReLU(), nn.Conv2d(n, n, 3, padding=1))

    def forward(self, x, last):
        return F.relu(self.conv(torch.cat([x, last], 1)) + x)


class Flash(nn.Module):
    """DreamX's network. Every block also sees the frame before; the first frame sees itself."""
    def __init__(self, channels=48, n=128, blocks=8):
        super().__init__()
        self.pre_shuffle = nn.Sequential(nn.Conv2d(channels, 4 * n, 3, padding=1), nn.PixelShuffle(2), nn.ReLU())
        self.blocks = nn.ModuleList(Before(n) for _ in range(blocks))
        self.final = nn.Conv2d(n, channels, 3, padding=1)

    def forward(self, x, ratio, keep):
        """keep: what each block saw last, for the next group of frames."""
        x = self.pre_shuffle(x)
        for i, one in enumerate(self.blocks):
            last = torch.cat([keep.get(i, x[:1]), x[:-1]])
            keep[i] = x[-1:].clone()
            x = one(x, last)
        return self.final(x)


def look(path, ratio=None):
    """What the names in front of LBH's enlarging network are, or None for DreamX's. Raises if the file can't be used, or not for this ratio."""
    import os
    from safetensors import safe_open
    name = os.path.basename(path)
    with safe_open(path, "pt") as f:
        names = list(f.keys())
        start = next((n[:-len("conv_in.weight")] for n in names if n.endswith("conv_in.weight") and "downscaler" not in n), None)       # LBH's file holds a second network, which makes clips smaller
        if start is None and "pre_shuffle.0.weight" not in names:
            raise ValueError(f"upscaler: {name} holds no network that this node knows. Choose {LBH} ({FROM}), or pixels.")
        channels = f.get_slice("pre_shuffle.0.weight" if start is None else start + "conv_in.weight").get_shape()[1]
    if channels != 48:
        raise ValueError(f"upscaler: {name} is for latents with {channels} channels. MAGI-2 has 48, those of the Wan 2.2 VAE. Choose {LBH} ({FROM}), or pixels.")
    if start is None and ratio not in (None, 2):
        raise ValueError(f"upscaler: {name} only doubles the size, and here it is {ratio:.3g} times. Set scale to 0.5, or choose {LBH} ({FROM}).")
    return start


def load(path):
    """The network in a file: (network, whether it can only double the size)."""
    from safetensors import safe_open
    start = look(path)
    with safe_open(path, "pt") as f:
        state = {n[len(start or ""):]: f.get_tensor(n) for n in f.keys() if n.startswith(start or "")}
    with torch.device("meta"):
        net = Flash() if start is None else Resizer()
    net.load_state_dict(state, assign=True)
    return net.eval().requires_grad_(False), start is None


def by_network(path, device, check=lambda: None, kind=torch.float16):
    """enlarge(clean [48, T, h, w], H, W) -> [48, T, H, W], both normalised, as small.by_vae(). The same factor both ways, that of the width; what is too much at the bottom is cut off."""
    def enlarge(clean, H, W):
        net, twice = load(path)
        ratio = W / clean.shape[-1]
        if twice and ratio != 2:
            look(path, ratio)
        net, keep, out = net.to(device, kind), {}, []
        for some in clean.split(TOGETHER, 1):
            check()
            x = net(some.to(device, kind).transpose(0, 1), ratio, keep)[..., :H, :W].float()
            out.append(F.pad(x, (0, 0, 0, H - x.shape[-2]), mode="replicate").transpose(0, 1).cpu())
        return torch.cat(out, 1)
    return enlarge

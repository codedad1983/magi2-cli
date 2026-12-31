"""Small networks that enlarge a clip between two sizes, each known by the names in its file. In the latents of the Wan 2.2 VAE, without the way through the pictures:
LBH's Wan 2.2 resizer (any ratio, every latent frame alone), the same trained further by us (it also sees the frames before) and DreamX-Creator's Flash upsampler (only twice the size, looks at the latent frame before).
Between, ours (any ratio): takes the first layers of the VAE's decoder and the last ones of its encoder along, but never makes pictures.
Between decoding and encoding: Pictures, ours (any ratio), in place of the plain filter.
Rebuilt from the authors' code: github.com/LBH-123-AI/Comfyui-Wan-latent-Resizer and github.com/AMAP-ML/DreamX-Creator, both Apache 2.0."""
import logging
import os

import torch
import torch.nn.functional as F
from torch import nn

log = logging.getLogger("MAGI-2 Home")
TOGETHER = 4                                                          # latent frames at once
CALM, APART = .45, .36                                                # how alike two latent frames of one shot are at least, and those of two shots at most
LAYERS = 400e3                                                        # bytes per large latent pixel that by_layers() takes, for one latent frame
LBH, FROM = "wan2.2_latent_resizer_fp16.safetensors", "102 MB, huggingface.co/LBH-123-AI/Wan-latent-Resizer"
OURS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wan2.2_picture_upscaler_v2_mamad8.safetensors")          # comes with the nodes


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
        """told: one for each frame, or one for each place of each frame."""
        told = self.emb_layers(told)
        scale, shift = (told[..., None, None] if told.ndim == 2 else told.permute(0, 3, 1, 2)).chunk(2, 1)
        return x + self.out_layers(self.out_norm(self.in_layers(x)) * (1 + scale) + shift)


class Past(nn.Module):
    """Adds what the two latent frames before hold at the same place. Untrained it adds nothing."""
    def __init__(self, n):
        super().__init__()
        self.norm, self.conv = norm(n), nn.Conv2d(3 * n, n, 1)
        nn.init.zeros_(self.conv.weight), nn.init.zeros_(self.conv.bias)

    def forward(self, x, keep, i, clips):
        h = F.silu(self.norm(x)).unflatten(0, (clips, -1))
        h = torch.cat([keep[i] if i in keep else h.new_zeros(clips, 2, *h.shape[2:]), h], 1)
        keep[i] = h[:, -2:].clone()
        return x + self.conv(torch.cat([h[:, 2:], h[:, 1:-1], h[:, :-2]], 2).flatten(0, 1))


class Grow(nn.Module):
    """The plain filter, and beside it the four small places around each large one, unmixed. It also tells where each large place lies between the small ones: a pattern that repeats, after 4 places at 1.333.
    Untrained it is the plain filter."""
    def __init__(self, n, told):
        super().__init__()
        self.place = nn.Sequential(nn.Linear(8, told), nn.SiLU(), nn.Linear(told, told))
        self.four, self.four_norm, self.four_gate = nn.Conv2d(4 * n, n, 1), norm(n), nn.Linear(8, 4 * n)
        for x in (self.place[2], self.four, self.four_gate):
            nn.init.zeros_(x.weight), nn.init.zeros_(x.bias)

    def forward(self, x, ratio):
        """-> (the large x, [H, W, told])"""
        big = F.interpolate(x, scale_factor=ratio * (1 + 1e-12), mode="bilinear")
        at = [(torch.arange(n, device=x.device, dtype=torch.float64) + .5) / ratio - .5 for n in big.shape[-2:]]
        y, z = (torch.stack([(2 * torch.pi * a).sin(), (2 * torch.pi * a).cos(), (4 * torch.pi * a).sin(), (4 * torch.pi * a).cos()], -1).to(x.dtype) for a in at)
        where = torch.cat([y[:, None].expand(-1, len(z), -1), z[None].expand(len(y), -1, -1)], -1)
        (top, low), (left, right) = ([(a.floor().long() + i).clamp(0, n - 1) for i in (0, 1)] for a, n in zip(at, x.shape[-2:]))
        x = self.four_norm(x)
        four = torch.cat([x[:, :, rows][..., columns] for rows in (top, low) for columns in (left, right)], 1)
        return big + self.four(four * (1 + self.four_gate(where).permute(2, 0, 1))), self.place(where)


class Fine(nn.Module):
    """A second way beside LBH's, with twice as many places in both directions and m channels: thin lines and the borders of moving things are easier to move there. Untrained it adds nothing."""
    def __init__(self, n, told, m, blocks=10, small=4):
        super().__init__()
        self.open = nn.Sequential(norm(n), nn.SiLU(), nn.Conv2d(n, 4 * m, 3, padding=1), nn.PixelShuffle(2))
        self.grow, self.norm = Grow(m, told), norm(m)
        self.blocks, self.past = nn.ModuleList(Block(m, told) for _ in range(blocks)), nn.ModuleList(Past(m) for _ in range(blocks))
        self.into, self.last, self.small = nn.Conv2d(4 * m, n, 1), nn.Conv2d(4 * m, n, 1), small
        for x in (self.into, self.last, *(one.out_layers[2] for one in self.blocks)):
            nn.init.zeros_(x.weight), nn.init.zeros_(x.bias)

    def forward(self, x, told, ratio, keep, clips, size):
        """-> what is added to LBH's way before and after its blocks at the large size"""
        x = self.open(x)
        for i, (one, past) in enumerate(zip(self.blocks, self.past)):
            if i == self.small:
                x, where = self.grow(x, ratio)
                x, told = x[..., :2 * size[0], :2 * size[1]], told[:, None, None] + where[:2 * size[0], :2 * size[1]]
            x = past(one(x, told), keep, ("fine", i), clips)
        x = F.pixel_unshuffle(F.silu(self.norm(x)), 2)
        return self.into(x), self.last(x)


class Resizer(nn.Module):
    """LBH's network: 10 blocks at the small size, a plain filter, 10 blocks at the large one. It is told the ratio.
    more: what we added to it. It sees the frames before, and it is told which frame is the first of the clip and where each large place lies between the small ones. fine: the channels of the second way, 0 without it, deep: its blocks."""
    def __init__(self, channels=48, n=256, blocks=10, told=64, more=False, fine=0, deep=10):
        super().__init__()
        half = lambda: nn.ModuleList(x for i in range(blocks) for x in (*([Look(n)] if i in (1, blocks - 1) else ()), Block(n, told)))
        self.conv_in = nn.Conv2d(channels, n, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, told), nn.SiLU(), nn.Linear(told, told))
        self.in_blocks, self.out_blocks = half(), half()
        self.norm_out, self.conv_out = norm(n), nn.Conv2d(n, channels, 3, padding=1)
        self.more, self.fine = more, Fine(n, told, fine, deep) if fine else None
        if more:
            self.first, self.grow = nn.Embedding(4, told), Grow(n, told)
            self.in_past, self.out_past = (nn.ModuleList(Past(n) for _ in range(blocks)) for _ in range(2))
            nn.init.zeros_(self.first.weight)

    def forward(self, x, ratio, keep, clips=1):
        """x: the frames of one clip, or of several of the same length one after the other. keep: what it saw last, for the next group of frames."""
        told = self.embed(x.new_tensor([[ratio - 1]]))
        if self.more:
            at, n = keep.get("at", 0), len(x) // clips
            keep["at"] = at + n
            told = told + self.first(torch.arange(at, at + n, device=x.device).clamp(max=3)).repeat(clips, 1)
        x = small = self.half(self.in_blocks, self.conv_in(x), told, keep, clips, "in")
        if self.more:
            x, where = self.grow(x, ratio)
            if self.fine:
                into, last = self.fine(small, told, ratio, keep, clips, x.shape[-2:])
                x = x + into
            told = told[:, None, None] + where
        else:
            x = F.interpolate(x, scale_factor=ratio * (1 + 1e-12), mode="bilinear")
        x = self.half(self.out_blocks, x, told, keep, clips, "out")
        return self.conv_out(F.silu(self.norm_out(x + last if self.fine else x)))

    def half(self, blocks, x, told, keep, clips, name):
        n = 0
        for one in blocks:
            x = one(x, told)
            if self.more and isinstance(one, Block):
                x = getattr(self, name + "_past")[n](x, keep, (name, n), clips)
                n += 1
        return x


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


class Part(nn.Module):
    """Adds to each place what it finds around it. A quarter of what it looks at comes from the picture before."""
    def __init__(self, n):
        super().__init__()
        self.a, self.b = nn.Conv2d(n, n, 3, padding=1), nn.Conv2d(n, n, 3, padding=1)
        nn.init.zeros_(self.b.weight), nn.init.zeros_(self.b.bias)

    def forward(self, x, keep, i, clips):
        k = x.shape[1] // 4
        old = x[:, :k].unflatten(0, (clips, -1))
        first = keep[i] if i in keep else old[:, :1]
        keep[i] = old[:, -1:].clone()
        return x + self.b(F.silu(self.a(torch.cat([torch.cat([first, old[:, :-1]], 1).flatten(0, 1), x[:, k:]], 1))))


class Pictures(nn.Module):
    """Enlarges decoded pictures by any factor: the plain filter, and what a network adds to it. It works on places of 2 x 2 dots, sees the picture before and after, and what it found in the ones before.
    Untrained it is the plain filter."""
    def __init__(self, n=96, small=8, large=2):
        super().__init__()
        self.open, self.close = nn.Conv2d(36, n, 3, padding=1), nn.Conv2d(n, 12, 3, padding=1)
        self.small, self.large = (nn.ModuleList(Part(n) for _ in range(k)) for k in (small, large))
        self.four, self.gate, self.place = nn.Conv2d(4 * n, n, 1), nn.Linear(8, 4 * n), nn.Linear(8, n)
        for x in (self.close, self.four, self.gate, self.place):
            nn.init.zeros_(x.weight), nn.init.zeros_(x.bias)

    def wider(self, x, ratio):
        """The plain filter and the four small places around each large one, weighed by where it lies between them."""
        big = F.interpolate(x, scale_factor=ratio * (1 + 1e-12), mode="bilinear")
        at = [(torch.arange(n, device=x.device, dtype=torch.float64) + .5) / ratio - .5 for n in big.shape[-2:]]
        y, z = (torch.stack([(2 * torch.pi * a).sin(), (2 * torch.pi * a).cos(), (4 * torch.pi * a).sin(), (4 * torch.pi * a).cos()], -1).to(x.dtype) for a in at)
        where = torch.cat([y[:, None].expand(-1, len(z), -1), z[None].expand(len(y), -1, -1)], -1)
        (top, low), (left, right) = ([(a.floor().long() + i).clamp(0, n - 1) for i in (0, 1)] for a, n in zip(at, x.shape[-2:]))
        x = x.permute(0, 2, 3, 1)
        four = torch.cat([x.index_select(1, rows).index_select(2, columns) for rows in (top, low) for columns in (left, right)], -1)
        return big + (F.linear(four * (1 + self.gate(where)), self.four.weight.flatten(1), self.four.bias) + self.place(where)).permute(0, 3, 1, 2)

    def forward(self, p, ratio, keep, after=None, clips=1):
        """p: the pictures of one clip, or of several of the same length, from 0 to 1. after: the picture that follows. keep: what it saw last, for the next group."""
        v = p.unflatten(0, (clips, -1))
        first, last = keep.get("last", v[:, :1]), v[:, -1:] if after is None else after
        keep["last"] = v[:, -1:].clone()
        x = torch.cat([v, torch.cat([first, v[:, :-1]], 1), torch.cat([v[:, 1:], last], 1)], 2).flatten(0, 1)
        x = self.open(F.pixel_unshuffle(x - .5, 2).to(self.open.weight.dtype, memory_format=torch.channels_last))
        for i, one in enumerate(self.small):
            x = one(x, keep, ("small", i), clips)
        x = self.wider(x, ratio)
        for i, one in enumerate(self.large):
            x = one(x, keep, ("large", i), clips)
        x = F.pixel_shuffle(self.close(F.silu(x)), 2)
        plain = F.interpolate(p.float(), scale_factor=ratio, mode="bicubic")
        H, W = (min(a, b) for a, b in zip(x.shape[-2:], plain.shape[-2:]))
        return plain[..., :H, :W] + x[..., :H, :W].float()


class Near(nn.Module):
    """Adds to each place what it finds around it. A quarter of what it looks at is one moment older."""
    def __init__(self, n):
        super().__init__()
        self.a, self.b, self.gain = nn.Conv2d(n, n, 3, padding=1), nn.Conv2d(n, n, 3, padding=1), nn.Parameter(torch.ones(n, 1, 1))

    def forward(self, x, keep, i):
        h = even(x) * self.gain
        k = h.shape[1] // 4
        old = torch.cat([keep.get(i, h[:1, :k]), h[:, :k]])
        keep[i] = old[-1:].clone()
        return x + self.b(F.silu(self.a(torch.cat([old[:-1], h[:, k:]], 1))))


def even(x):
    """Every place with strength 1."""
    return x * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + 1e-6).to(x.dtype)


class Thin(nn.Module):
    """Thin steps at 1/2 and 1/4 of the size, for detail that one matrix per 8 x 8 dots can't make. From hidden pictures to what is added to them or, with `to`, to so many channels at 1/8 of the size. know: channels at 1/8 that come with them."""
    def __init__(self, hidden, a, b, parts, know=0, to=0):
        super().__init__()
        many = lambda n: nn.ModuleList(Near(n) for _ in range(parts))
        self.into, self.two, self.down, self.four = nn.Conv2d(4 * hidden, a, 3, padding=1), many(a), nn.Conv2d(4 * a, b, 1), many(b)
        self.know, self.gives, self.out = nn.Conv2d(know, 4 * b, 1) if know else None, to, nn.Conv2d(4 * b if to else a, to or 4 * hidden, 1)
        if not to:
            self.up, self.last = nn.Conv2d(b, 4 * a, 1), many(a)

    def forward(self, p, keep, name, x=None):
        def all_of(part, h):
            for i, one in enumerate(getattr(self, part)):
                h = one(h, keep, (name, part, i))
            return h
        h = all_of("two", self.into(F.pixel_unshuffle(p, 2)))
        q = self.down(F.pixel_unshuffle(h, 2))
        q = all_of("four", q if self.know is None else q + F.pixel_shuffle(self.know(x), 2))
        if self.gives:
            return self.out(F.silu(F.pixel_unshuffle(q, 2)))
        return F.pixel_shuffle(self.out(F.silu(all_of("last", h + F.pixel_shuffle(self.up(q), 2)))), 2)


class Between(nn.Module):
    """From what the VAE's decoder knows after its first layers to what its encoder expects in front of its last ones, both at 1/8 of the picture. It works on moments of two pictures; the first is a single one.
    It lays out what it knows as `hidden` pictures, one value for each dot, and the plain filter enlarges those."""
    def __init__(self, known, m, before, hidden, n, after, out, draw=None, read=None):
        super().__init__()
        self.which, self.shift = nn.Parameter(torch.zeros(3, m, known)), nn.Parameter(torch.zeros(3, m, 1))                     # the first moment of a clip, and the first and second of a latent frame
        self.before, self.after = nn.ModuleList(Near(m) for _ in range(before)), nn.ModuleList(Near(n) for _ in range(after))
        self.hide, self.near, self.open, self.close = nn.Conv2d(m, 64 * hidden, 1), nn.Conv2d(m, n, 1), nn.Conv2d(64 * hidden, n, 3, padding=1), nn.Conv2d(n, out, 3, padding=1)
        self.register_buffer("mean", torch.zeros(out)), self.register_buffer("std", torch.ones(out))
        self.draw, self.read = Thin(hidden, *draw, know=m) if draw else None, Thin(hidden, *read, to=n) if read else None      # each (a, b, parts) of Thin: before and after enlarging
        self.deep = 0                                                                         # so many more blocks of the decoder run in front of it

    def forward(self, x, ratio, H, W, keep):
        """x: moments [t, known, h, w] -> [t, out, H, W]. keep: what it saw last, for the next moments."""
        at = keep.get("at", 0)
        keep["at"] = at + len(x)
        k = torch.tensor([0 if i == 0 else 1 + (i - 1) % 2 for i in range(at, at + len(x))], device=x.device)
        x = (self.which[k] @ even(x).to(self.which.dtype).flatten(2) + self.shift[k]).unflatten(2, x.shape[-2:]).contiguous(memory_format=torch.channels_last)
        for i, one in enumerate(self.before):
            x = one(x, keep, ("before", i))
        fit = lambda x, h, w: F.pad(x[..., :h, :w], (0, w - min(w, x.shape[-1]), 0, h - min(h, x.shape[-2])), mode="replicate")
        hidden = F.pixel_shuffle(self.hide(x), 8)
        if self.draw is not None:
            hidden = hidden + self.draw(hidden, keep, "draw", x)
        big = fit(F.interpolate(hidden, scale_factor=ratio * (1 + 1e-12), mode="bicubic"), 8 * H, 8 * W)
        x = self.open(F.pixel_unshuffle(big, 8)) + fit(F.interpolate(self.near(x), scale_factor=ratio * (1 + 1e-12), mode="bilinear"), H, W)
        if self.read is not None:
            x = x + self.read(big, keep, "read")
        for i, one in enumerate(self.after):
            x = one(x, keep, ("after", i))
        return self.close(F.silu(x)).float() * self.std.float().view(-1, 1, 1) + self.mean.float().view(-1, 1, 1)


def look(path, ratio=None):
    """("latents", what the names in front of LBH's enlarging network are), ("twice", "") for DreamX's, ("between", "") for ours with layers of the VAE
    or ("pictures", "") for ours between decoding and encoding.
    Raises if the file can't be used, or not for this ratio."""
    from safetensors import safe_open
    name = os.path.basename(path)
    with safe_open(path, "pt") as f:
        names = list(f.keys())
        if {"open.weight", "close.weight", "four.weight"} <= set(names):
            return "pictures", ""
        if {"which", "hide.weight", "near.weight"} <= set(names):
            return "between", ""
        start = next((n[:-len("conv_in.weight")] for n in names if n.endswith("conv_in.weight") and "downscaler" not in n), None)       # LBH's file holds a second network, which makes clips smaller
        if start is None and "pre_shuffle.0.weight" not in names:
            raise ValueError(f"upscaler: {name} holds no network that this node knows. Choose {LBH} ({FROM}), or pixels.")
        channels = f.get_slice("pre_shuffle.0.weight" if start is None else start + "conv_in.weight").get_shape()[1]
    if channels != 48:
        raise ValueError(f"upscaler: {name} is for latents with {channels} channels. MAGI-2 has 48, those of the Wan 2.2 VAE. Choose {LBH} ({FROM}), or pixels.")
    if start is None and ratio not in (None, 2):
        raise ValueError(f"upscaler: {name} only doubles the size, and here it is {ratio:.3g} times. Set scale to 0.5, or choose {LBH} ({FROM}).")
    return ("twice", "") if start is None else ("latents", start)


def scales(path):
    """What our network with layers of the VAE was trained for, small width / large width: [(least, most)], from its file ("scales": "0.4-0.95" or "0.5, 0.65-0.78"). v2 doesn't say it."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        text = (f.metadata() or {}).get("scales") or "0.5, 0.65-0.78"
    try:
        return [(float(one.split("-")[0]), float(one.split("-")[-1])) for one in text.split(",")]
    except ValueError:
        return []


def parts(state):
    """What we added to LBH's network, as the names in a file tell it."""
    return dict(more="first.weight" in state, fine=len(state.get("fine.norm.weight", ())), deep=len({n.split(".")[2] for n in state if n.startswith("fine.blocks.")}))


def load(path):
    """The network in a file: (network, whether it can only double the size)."""
    from safetensors import safe_open
    kind, start = look(path)
    with safe_open(path, "pt") as f:
        state = {n[len(start):]: f.get_tensor(n) for n in f.keys() if n.startswith(start)}
    deep = int(state.pop("deep", 0)) if kind == "between" else 0
    with torch.device("meta"):
        if kind == "pictures":
            small, large = (len({n.split(".")[1] for n in state if n.startswith(part)}) for part in ("small.", "large."))
            net = Pictures(len(state["open.weight"]), small, large)
        elif kind == "between":
            before, after = (len({n.split(".")[1] for n in state if n.startswith(part)}) for part in ("before.", "after."))
            net = Between(state["which"].shape[2], state["which"].shape[1], before, len(state["hide.bias"]) // 64, len(state["open.bias"]), after, len(state["close.bias"]),
                          *((len(state[k + ".into.bias"]), len(state[k + ".down.bias"]), len({n.split(".")[2] for n in state if n.startswith(k + ".two.")})) if k + ".out.weight" in state else None for k in ("draw", "read")))
            net.deep = deep
        else:
            net = Flash() if kind == "twice" else Resizer(**parts(state))
    net.load_state_dict(state, assign=True)
    return net.eval().requires_grad_(False), kind == "twice"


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


def by_pictures(path, vae, device, check=lambda: None, kind=None):
    """enlarge(clean [48, T, h, w], H, W) -> [48, T, H, W]: decoded, enlarged by the network, encoded again."""
    from .small import by_vae
    kind = kind or (torch.float32 if device.type == "cpu" else torch.float16)
    return by_vae(vae, device, check, lambda: load(path)[0].to(device, kind).to(memory_format=torch.channels_last))


def has_layers(vae):
    """Whether this is ComfyUI's own Wan 2.2 VAE, whose layers by_layers() uses."""
    try:
        from comfy.ldm.wan.vae2_2 import WanVAE
        return type(vae.first_stage_model) is WanVAE and vae.first_stage_model.patch_size == 2
    except (ImportError, AttributeError):
        return False


def _through(layers, x, known, at):
    """Some layers of the VAE. known: what each convolution keeps from the moments before, at: the number of the next one."""
    from comfy.ldm.wan.vae2_2 import CausalConv3d, Down_ResidualBlock, ResidualBlock
    for one in layers:
        if isinstance(one, CausalConv3d):
            i, last = at[0], x[:, :, -2:].clone()
            if last.shape[2] < 2 and known[i] is not None:
                last = torch.cat([known[i][:, :, -1:], last], 2)
            x, known[i] = one(x, known[i]), last
            at[0] += 1
        else:
            x = one(x, known, at) if isinstance(one, (ResidualBlock, Down_ResidualBlock)) else one(x)
    return x


def shots(clean):
    """clean: [48, T, h, w] -> the latent frames with which a shot begins, the first one too. Another shot begins where the latent frames on both sides of one have little in common, but each of them much with its next neighbour.
    A latent frame that holds both shots stays alone. A fast camera, dissolves and flashes are no change."""
    x = clean.float().transpose(0, 1)
    x = F.normalize((x - x.mean((2, 3), keepdim=True)).flatten(1), dim=1)
    like = lambda n: [0.] * n + (x[n:] * x[:-n]).sum(1).tolist()       # of latent frame i and the one n before it
    one, two = like(1), like(2)
    between = [i for i in range(2, len(x) - 2) if two[i + 1] < min(APART, .5 * min(one[i - 1], one[i + 2])) and min(one[i - 1], one[i + 2]) > CALM]
    return sorted({0, *(i for i in between if i + 1 not in between), *(i + 1 for i in between if i - 1 not in between and i + 1 not in between)})


def by_layers(path, vae, device, check=lambda: None, kind=None):
    """enlarge(clean [48, T, h, w], H, W) -> [48, T, H, W], one latent frame after the other: the first layers of the VAE's decoder, the network, the last layers of its encoder. No pictures."""
    kind = kind or (torch.float32 if device.type == "cpu" else torch.bfloat16)                 # as it was trained

    def enlarge(clean, H, W):
        from comfy import model_management as mm
        from comfy.latent_formats import Wan22
        from comfy.ldm.wan.vae2_2 import count_conv3d
        z, ratio = Wan22().process_out(clean.float()[None]), W / clean.shape[-1]
        vae.throw_exception_if_invalid()
        with mm.cuda_device_context(vae.device):
            mm.load_models_gpu([vae.patcher], memory_required=LAYERS * H * W + os.path.getsize(path), force_full_load=vae.disable_offload)
            net, model = load(path)[0].to(device, kind).to(memory_format=torch.channels_last), vae.first_stage_model
            decoder, encoder, out = model.decoder, model.encoder, []
            x = model.conv2(z.to(vae.device, vae.vae_dtype))
            starts = shots(clean) if os.environ.get("MAGI2_UPSCALE_CUT_RESET", "1") != "0" else [0]
            if len(starts) > 1:
                log.info("Enlarging: each shot by itself. They begin with the latent frames %s.", ", ".join(map(str, starts)))
            for a, b in zip(starts, [*starts[1:], x.shape[2]]):
                known, behind, keep = [None] * count_conv3d(decoder), [None] * count_conv3d(encoder), {}            # what the layers have seen of one shot would show through the next one for half a second
                for n, i in enumerate([*[a] * (a > 0), *range(a, b)]):       # a clip's first latent frame holds one picture, all others four. So a later shot begins twice, and what comes first goes away
                    check()
                    at = [0]
                    y = decoder.upsamples[0](_through([decoder.conv1, *decoder.middle], x[:, :, i:i + 1], known, at), known, at, n == 0)
                    y = _through(decoder.upsamples[1].upsamples[:net.deep], y, known, at)
                    y = net(y[0].transpose(0, 1).to(device), ratio, 2 * H, 2 * W, keep)
                    y = _through([*encoder.downsamples[2:], *encoder.middle, *encoder.head], y.transpose(0, 1)[None].to(vae.device, vae.vae_dtype), behind, [0])
                    if n or not a:
                        out.append(y)
            latent = model.conv1(torch.cat(out, 2)).chunk(2, dim=1)[0]
            return Wan22().process_in(latent.cpu().float())[0]
    return enlarge

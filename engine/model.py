"""The full MAGI-2 on one card, one clip at a time.

The experts are 96% of the model. The loader (loader.py) brings them from the SSD, one head after the other. Everything else,
the trunk, is there in 8 bits: on the card, or in RAM as far as it does not fit (trunk.py)."""
import torch
import torch.nn.functional as F

from . import experts, kernels as k
from .trunk import Shuttle, layer_keys, layer_sizes
from .layout import EXPERT_LAYERS, HEADS, LAYERS, ROUTE_SCALE, STREAMS, WIDTH, FPS, lengths, noise, rope, time_features, tokens

CHUNK = 8192


class Matrix:
    """An INT8 matrix with one scale per output row. Four layers have one matrix each for video, sound and text."""
    def __init__(self, file, key, rows, device):
        w, s = file.tensor(key + ".weight").to(device), file.tensor(key + ".weight_scale").to(device)
        self.mods = len(w) // rows
        self.parts = [(w[i * rows:(i + 1) * rows], s[i * rows:(i + 1) * rows]) for i in range(self.mods)]

    def __call__(self, kind=0):
        return self.parts[kind if self.mods > 1 else 0]


def pick(w, kind):
    return w[kind if len(w) > 1 else 0]


class Layer:
    def __init__(self, file, i, device):
        name = f"block.layers.{i}."
        get = lambda key, *shape: file.tensor(f"{name}{key}.weight").to(device).view(-1, *shape).contiguous()
        dense = lambda key, rows: Matrix(file, name + key, rows, device)
        self.i, self.moe = i, i in EXPERT_LAYERS
        self.norm, gate = get("attention.pre_norm", WIDTH), get("attention.linear_g", 64, WIDTH)
        self.gate = [(pick(gate, m) * pick(self.norm, m)).contiguous() for m in range(max(len(gate), len(self.norm)))]
        self.qkv, self.proj = dense("attention.linear_qkv", 10240), dense("attention.linear_proj", WIDTH)
        self.q_norm, self.k_norm = get("attention.q_norm", 128), get("attention.k_norm", 128)
        self.sinks = file.tensor(name + "attention.sinks").to(device)
        self.mixers = [(get(n + ".proj", 24, STREAMS * WIDTH), file.tensor(f"{name}{n}.bias").to(device).float().contiguous()) for n in ("mhc_attn", "mhc_mlp")]
        self.mlp_norm = get("mlp.pre_norm", WIDTH)
        if self.moe:
            self.split, self.merge = dense("mlp.split_linear", 8192), dense("mlp.merge_linear", WIDTH)
            self.ffn = [(dense("mlp.shared_gate_up_proj", 4096), dense("mlp.shared_down_proj", WIDTH)),
                        (dense("mlp.modality_gate_up_proj", 4096), dense("mlp.modality_down_proj", WIDTH))]
            self.router = get("mlp.moe_mlp.router", 256, 512).bfloat16().contiguous().view(4096, 512)
            self.bias = file.tensor(name + "mlp.moe_mlp.router.expert_bias").to(device).contiguous().view(-1)
        else:
            self.ffn = [(dense("mlp.gate_up_proj", 32768), dense("mlp.down_proj", WIDTH))]


def attention(layer, x, clip):
    """x [T, 6144] -> [T, 6144], in place."""
    T, sizes = len(x), clip.sizes
    g, start = torch.empty((T, 64), device=x.device), 0
    for kind, n in enumerate(sizes if len(layer.gate) > 1 else [T]):
        k.gates(x[start:start + n], layer.gate[kind], g[start:start + n])
        start += n
    xq, sx = k.quant_in(x, layer.norm, sizes)
    if layer.qkv.mods == 1 and layer.proj.mods == 1 and len(layer.q_norm) == 1:
        packed = k.qkv8(xq, sx, *layer.qkv(), layer.q_norm[0].contiguous(), layer.k_norm[0].contiguous(), clip.rope)
        del xq, sx
        out = k.attend8(packed, layer.sinks, T, g)
        del packed
        xq, sx = k.quant_blocks(out)
        del out
        k.mm8(xq, sx, *layer.proj(), dst=x, bm=256)
        return x
    q, key, v = x.new_empty((64, T, 128)), x.new_empty((8, T, 128)), x.new_empty((8, T, 128))
    start = 0
    for kind, n in enumerate([T] if layer.qkv.mods == 1 else sizes):
        if n:
            sl = slice(start, start + n)
            raw = k.mm8(xq[sl], sx[sl], *layer.qkv(kind))
            k.norm_rope(raw, 0, 64, pick(layer.q_norm, kind), clip.rope, q, start)
            k.norm_rope(raw, 8192, 8, pick(layer.k_norm, kind), clip.rope, key, start)
            v[:, sl] = raw[:, 9216:].view(-1, 8, 128).transpose(0, 1)
            del raw
        start += n
    del xq, sx
    out = k.attention8(q, key, v, layer.sinks, g)
    del q, key, v
    xq, sx = k.quant_blocks(out)
    del out
    start = 0
    for kind, n in enumerate([T] if layer.proj.mods == 1 else sizes):
        if n:
            k.mm8(xq[start:start + n], sx[start:start + n], *layer.proj(kind), dst=x[start:start + n], bm=256)
        start += n
    return x


def feed_forward(layer, x, sizes):
    """x [T, 6144] -> the feed-forward result [T, 6144] and, in layers with experts, their input [T, 8192]."""
    xq, sx = k.quant_in(x, layer.mlp_norm, sizes)
    ff, start = torch.empty_like(x), 0
    (up, down), extra = layer.ffn[0], layer.ffn[1] if layer.moe else None
    for kind, n in enumerate(sizes):
        if n:
            sl = slice(start, start + n)
            a = k.gated_up(xq[sl], sx[sl], *up(kind))
            if extra:
                b = k.gated_up(xq[sl], sx[sl], *extra[0](kind))
                k.down(a, *down(kind), b, *extra[1](kind), out=ff[sl])
            else:
                k.down(a, *down(kind), out=ff[sl])
        start += n
    return ff, (k.mm8(xq, sx, *layer.split(), bm=256) if layer.moe else None)


class Clip:
    """One clip: its tokens, positions, text and first noise."""
    def __init__(self, model, text, width, height, seconds, seed, fps=FPS, start=None):
        t, a = lengths(seconds, fps)
        self.grid = t, height // 16, width // 16
        self.V, self.A = t * self.grid[1] * self.grid[2], a
        self.sizes = [self.V, a, len(text)]
        self.T = sum(self.sizes)
        self.rope = rope(self.grid, a, len(text), model.device, fps)
        self.text = model.project(text)
        if start is None:
            self.video, self.audio = noise((48, *self.grid), seed, "base_video", model.device), noise((a, 64), seed, "base_audio", model.device)
        else:
            self.video, self.audio = (x.detach().to(model.device, torch.float32, copy=True) for x in start)
            if tuple(self.video.shape) != (48, *self.grid) or tuple(self.audio.shape) != (a, 64):
                raise ValueError(f"The noise must have the shapes {(48, *self.grid)} and {(a, 64)}, not {tuple(self.video.shape)} and {tuple(self.audio.shape)}.")
        self.energy = {}

    def note(self, plan, layer, head, energy):
        """What each expert added in this step, for video, sound and text: the next step's plan follows it."""
        self.energy[head] = energy
        if len(self.energy) == HEADS:
            plan.saw(layer - 2, torch.stack([self.energy.pop(h) for h in range(HEADS)]))


class Model:
    def __init__(self, file, device="cuda", check=lambda: None, trunk=None):
        """trunk: the layers that wait in RAM, see trunk.py. All others stay on the card."""
        self.device, self.text, away = torch.device(device), None, trunk.away if trunk else []
        keys, rest = layer_keys(file)
        sizes, file = layer_sizes(file), file.load(self.device, check, keys=rest + [key for i in range(LAYERS) if i not in away for key in keys[i]])
        f = lambda key: file.tensor(key).to(device)
        self.embed = {n: (f(f"pre_adapter.{n}_embedder.weight"), f(f"pre_adapter.{n}_embedder.bias")) for n in ("video", "audio", "text")}
        self.final = [f(f"post_adapter.final_linear_{n}.weight") for n in ("video", "audio")]
        self.layers = {i: Layer(file, i, device) for i in range(LAYERS) if i not in away}
        self.shuttle = Shuttle(trunk, sizes, self.device) if away else None

    def project(self, text):
        """The text in the width of the model. Its matrix (0.5 GB) is needed only once."""
        if self.text is None:
            self.text = F.linear(text.to(self.device).float(), *self.embed.pop("text")).bfloat16()
        return self.text

    def embed_state(self, c, video, audio, tv, ta):
        """The four residual streams [T, 4 * 6144] at the start of a step. tv, ta: the noise levels, one number or one per token."""
        s = torch.empty((c.T, STREAMS * WIDTH), device=self.device, dtype=torch.bfloat16)
        for name, rows, first in (("video", tokens(video).float(), 0), ("audio", audio.float(), c.V)):
            for p in range(0, len(rows), CHUNK):
                part = rows[p:p + CHUNK]
                s[first + p:first + p + len(part)] = F.linear(part, *self.embed[name]).bfloat16()
        s[c.V + c.A:] = c.text
        times = torch.zeros(c.T, device=self.device)
        times[:c.V], times[c.V:c.V + c.A] = tv, ta
        s[:, :64] = time_features(64, times).bfloat16()
        return s

    def step(self, c, video, audio, tv, ta, plan, loader, tick):
        """One pass over the whole model: the velocities of video and sound. `tick` runs after every layer and may raise."""
        s = self.embed_state(c, video, audio, tv, ta)
        done = first = None                                        # results of the last two branches with their mixing weights, not yet in s:
        #                                                            both are added together, so s is written once a layer
        for i in range(LAYERS):
            layer = self.layers.get(i) or Layer(self.shuttle.get(i), i, self.device)
            x, post, res = k.mix(s, done, layer.mixers[0], c.sizes, first)
            done = first = None
            attention(layer, x, c)
            first = x, post, res
            x, post, res = k.mix(s, None, layer.mixers[1], c.sizes, first)
            ff, src = feed_forward(layer, x, c.sizes)
            del x
            if layer.moe:
                src = src.view(-1, HEADS, 512)                       # every head's rows are replaced by its result
                tok, w, counts = k.route_all(src.contiguous(), layer.router, layer.bias, ROUTE_SCALE)
                for h in range(HEADS):
                    bank = loader.get((layer.i, h))
                    weights = experts.decode_planes(bank["data"], bank["where"], bank["level"], bank["side"])
                    c.note(plan, layer.i, h, experts.add_head(weights, src, h, tok[h], w[h], counts[h], c.sizes))       # in place
                    loader.release()
                    del bank, weights
                q, scale = k.quant_blocks(src.flatten(1))
                k.mm8(q, scale, *layer.merge(), out=ff, bm=256)
                del src, tok, w, counts, q, scale
                done = ff, post, res
            else:
                k.mix(s, (ff, post, res), first=first)
                first = None
            del ff, post, res, layer
            if i not in self.layers:
                self.shuttle.done(i)
            tick()
        out = []
        for w, first, n in ((self.final[0], 0, c.V), (self.final[1], c.V, c.A)):
            parts = []
            for p in range(first, first + n, CHUNK):
                t = s[p:min(first + n, p + CHUNK)].float()
                parts.append(F.linear(t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6), w))
            out.append(torch.cat(parts))
        return out[0].reshape(*c.grid, -1).permute(3, 0, 1, 2), out[1]
